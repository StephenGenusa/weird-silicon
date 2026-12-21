# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Feasibility check for "Option B": autoregressive autocomplete inside GSUB.

A GSUB autocomplete has to be a character-level language model whose whole memory is one
discrete state glyph, i.e. a deterministic automaton with S states and S x |alphabet|
transition rules. This script measures how good such a model can be *before* building a
font for it: it trains the same quantised recurrent network as the classifier, but as a
next-character predictor, extracts the exact automaton and reports held-out bits per
character and greedy continuations of unseen prefixes, next to plain n-gram baselines.
"""
import argparse
import collections
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from data import imdb_sentences, load_splits
from train import Grid, mlp

ALPHABET = "abcdefghijklmnopqrstuvwxyz '.,"
C2I = {c: i for i, c in enumerate(ALPHABET)}
V = len(ALPHABET)


def clean(s):
    s = s.lower()
    out = []
    for ch in s:
        if ch in C2I:
            out.append(ch)
        elif ch in "!?;:":
            out.append(".")
        elif ch in "-/\"()":
            out.append(" ")
    return " ".join("".join(out).split())


# ----------------------------------------------------------------------------- n-gram baselines

class NGram:
    """Interpolated absolute-discounting character n-gram model."""

    def __init__(self, order, discount=0.7):
        self.order, self.d = order, discount
        self.counts = [collections.defaultdict(lambda: np.zeros(V, dtype=np.float64)) for _ in range(order)]

    def fit(self, texts):
        for t in texts:
            ids = [C2I[c] for c in t]
            pad = [C2I[" "]] * (self.order - 1) + ids
            for i in range(len(ids)):
                for k in range(self.order):
                    ctx = tuple(pad[i + self.order - 1 - k:i + self.order - 1])
                    self.counts[k][ctx][pad[i + self.order - 1]] += 1
        return self

    def dist(self, hist):
        p = np.full(V, 1.0 / V)
        for k in range(self.order):
            ctx = tuple(hist[len(hist) - k:]) if k else ()
            c = self.counts[k].get(ctx)
            if c is None:
                break
            tot = c.sum()
            nz = (c > 0).sum()
            p = np.maximum(c - self.d, 0) / tot + (self.d * nz / tot) * p
        return p

    def bits_per_char(self, texts):
        bits, n = 0.0, 0
        for t in texts:
            ids = [C2I[c] for c in t]
            pad = [C2I[" "]] * (self.order - 1) + ids
            for i in range(len(ids)):
                p = self.dist(pad[i:i + self.order - 1])
                bits -= math.log2(p[ids[i]])
                n += 1
        return bits / n

    def contexts(self):
        return len(self.counts[-1])

    def greedy(self, prefix, n):
        ids = [C2I[" "]] * (self.order - 1) + [C2I[c] for c in prefix]
        out = []
        for _ in range(n):
            nxt = int(np.argmax(self.dist(ids[len(ids) - self.order + 1:] if self.order > 1 else [])))
            ids.append(nxt)
            out.append(ALPHABET[nxt])
        return "".join(out)


# ----------------------------------------------------------------------------- quantised RNN LM

class FsqLm(nn.Module):
    def __init__(self, levels, hidden=256, emb=24):
        super().__init__()
        self.g = Grid(levels)
        self.emb = nn.Embedding(V, emb)
        self.f = mlp(emb + self.g.d, hidden, 2 * self.g.d)
        self.h0 = nn.Parameter(torch.zeros(self.g.d))
        self.out = mlp(self.g.d, hidden, V)
        self.noise = 0.0

    def step(self, h, c):
        z, n = self.f(torch.cat([self.emb(c), h], -1)).chunk(2, -1)
        return self.g.quant(h + torch.sigmoid(z) * (torch.tanh(n) - h), self.noise)

    def forward(self, x):
        """x (B, T) char ids -> logits (B, T, V) predicting x[:, t] from the state before it."""
        B, T = x.shape
        h = self.g.quant(self.h0).expand(B, -1)
        logits = []
        for t in range(T):
            logits.append(self.out(h))
            h = self.step(h, x[:, t])
        return torch.stack(logits, 1)

    @torch.no_grad()
    def extract(self):
        noise, self.noise = self.noise, 0.0
        pts = self.g.points()
        S = self.g.n
        trans = np.zeros((S, V), dtype=np.int64)
        for c in range(V):
            trans[:, c] = self.g.code(self.step(pts, torch.full((S,), c, dtype=torch.long))).numpy()
        logp = torch.log_softmax(self.out(pts), -1).numpy() / math.log(2)
        init = int(self.g.code(self.g.quant(self.h0)))
        self.noise = noise
        return trans, logp, init


def automaton_bits(trans, logp, init, texts):
    bits, n = 0.0, 0
    for t in texts:
        s = init
        for ch in t:
            c = C2I[ch]
            bits -= float(logp[s, c])
            s = int(trans[s, c])
            n += 1
    return bits / n


def automaton_greedy(trans, logp, init, prefix, n):
    s = init
    for ch in prefix:
        s = int(trans[s, C2I[ch]])
    out = []
    for _ in range(n):
        c = int(np.argmax(logp[s]))
        out.append(ALPHABET[c])
        s = int(trans[s, c])
    return "".join(out)


def loop_period(text):
    """Smallest period p such that the last 3*p characters are periodic, or 0."""
    for p in range(1, len(text) // 3 + 1):
        tail = text[-3 * p:]
        if tail[:p] == tail[p:2 * p] == tail[2 * p:]:
            return p
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="4,4,4,4,4")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--train-sentences", type=int, default=200000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)

    _train, _dev, test, _ = load_splits()
    held = [clean(t) for t, _ in test]
    held = [t for t in held if len(t) >= 20]
    held_set = set(held)
    pool = [clean(s) for s in imdb_sentences()]
    pool = [s for s in pool if 20 <= len(s) <= 160 and s not in held_set]
    rng = np.random.RandomState(0)
    train = [pool[i] for i in rng.permutation(len(pool))[:a.train_sentences]]
    print(json.dumps({"train_sentences": len(train), "train_chars": sum(map(len, train)),
                      "heldout_sentences": len(held), "heldout_chars": sum(map(len, held))}), flush=True)

    res = {"alphabet_size": V, "heldout": "SST test sentences (unseen)", "ngram": {}, "automaton": {}}
    prefixes = [t[:max(12, len(t) // 2)] for t in held[:12]]
    grams = {}
    for order in (1, 2, 3, 4, 5):
        m = NGram(order).fit(train[:60000])
        grams[order] = m
        res["ngram"][str(order)] = {"bits_per_char": m.bits_per_char(held[:600]), "contexts": m.contexts()}
        print("n-gram order", order, json.dumps(res["ngram"][str(order)]), flush=True)

    levels = [int(x) for x in a.levels.split(",")]
    model = FsqLm(levels)
    S = model.g.n
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=a.steps, pct_start=0.05)
    order = np.argsort([len(t) for t in train], kind="stable")
    t0 = time.time()
    for step in range(a.steps):
        frac = step / a.steps
        model.noise = float(np.clip((0.8 - frac) / 0.3, 0, 1))
        start = np.random.randint(0, len(order) - a.batch)
        idx = order[start:start + a.batch]
        T = max(len(train[i]) for i in idx)
        x = torch.full((a.batch, T), C2I[" "], dtype=torch.long)
        mask = torch.zeros(a.batch, T)
        for r, i in enumerate(idx):
            ids = [C2I[c] for c in train[i]]
            x[r, :len(ids)] = torch.tensor(ids)
            mask[r, :len(ids)] = 1
        logits = model(x)
        loss = (nn.functional.cross_entropy(logits.reshape(-1, V), x.reshape(-1), reduction="none")
                * mask.reshape(-1)).sum() / mask.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == a.steps - 1:
            trans, logp, init = model.extract()
            bpc = automaton_bits(trans, logp, init, held[:300])
            print(json.dumps({"step": step, "train_bits": float(loss) / math.log(2), "heldout_bits_automaton": bpc,
                              "noise": model.noise, "elapsed_s": round(time.time() - t0)}), flush=True)

    trans, logp, init = model.extract()
    used = len({int(s) for s in np.unique(trans)})
    res["automaton"] = {
        "states": S, "states_used": used, "transition_rules": S * V,
        "bits_per_char": automaton_bits(trans, logp, init, held[:600]),
    }
    samples = []
    for p in prefixes:
        g = automaton_greedy(trans, logp, init, p, 60)
        samples.append({"prefix": p, "automaton": g, "automaton_loop_period": loop_period(g),
                        "ngram3": grams[3].greedy(p, 60), "ngram5": grams[5].greedy(p, 60)})
    res["samples"] = samples
    res["automaton"]["samples_looping_within_60_chars"] = sum(s["automaton_loop_period"] > 0 for s in samples)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["automaton"]))
    for s in samples[:6]:
        print(repr(s["prefix"]), "->", repr(s["automaton"]))


if __name__ == "__main__":
    main()

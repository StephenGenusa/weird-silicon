# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Train the discrete-state recurrent sentiment model that is later compiled into GSUB.

Architecture (everything the font will execute is discrete):

  word  --(learned embedding, finite-scalar-quantised)-->  word class  c_t in [C]   (one per head)
  head k:  h_t = Q( h_{t-1} + g * (n - h_{t-1}) ),  (g, n) = f_k(h_{t-1}, e_k(c_t))   S discrete states
  label  = sign( r(h^1_T, h^2_T, ...) )

f_k and r are small MLPs. Q_* rounds every coordinate of the state onto a fixed grid
(finite scalar quantisation); gradients pass through the rounding with the
straight-through estimator, so the network is trained *as* a finite-state machine.
After training every (state, input) pair is enumerated once to obtain the exact
transition tables that the font compiler turns into GSUB rules.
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

from data import DATA, load_splits
from refmodel import tokenize

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


# --------------------------------------------------------------------------- quantiser

class Grid:
    """Finite scalar quantiser on [-1, 1]^d with a mixed-radix integer code."""

    def __init__(self, levels):
        self.levels = list(levels)
        self.d = len(self.levels)
        self.n = int(np.prod(self.levels))
        self.half = torch.tensor([(l - 1) / 2.0 for l in self.levels])
        radix = [1]
        for l in self.levels[:-1]:
            radix.append(radix[-1] * l)
        self.radix = torch.tensor(radix)

    def to(self, device):
        self.half = self.half.to(device)
        self.radix = self.radix.to(device)
        return self

    def quant(self, x, noise=0.0):
        """x (..., d) -> straight-through quantised x (values stay in [-1, 1])."""
        xc = x.clamp(-1.0, 1.0)
        s = (xc + 1.0) * self.half
        if noise > 0.0:
            s = s + (torch.rand_like(s) - 0.5) * noise
        q = torch.round(s).clamp_min(0.0).minimum(2 * self.half) / self.half - 1.0
        return x + (q - x).detach()

    def code(self, xq):
        idx = torch.round((xq + 1.0) * self.half).long()
        return (idx * self.radix).sum(-1)

    def points(self):
        """All grid points ordered by code, shape (n, d)."""
        codes = torch.arange(self.n, device=self.half.device)
        cols = []
        for i, l in enumerate(self.levels):
            cols.append((codes // self.radix[i]) % l)
        idx = torch.stack(cols, -1).float()
        return idx / self.half - 1.0


def mlp(d_in, d_hidden, d_out):
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.SiLU(), nn.Linear(d_hidden, d_hidden), nn.SiLU(),
                         nn.Linear(d_hidden, d_out))


class FsqRnn(nn.Module):
    """K parallel recurrent heads (optionally one stacked head when K == 1).

    Every head has its own word-class channel: the same word may fall into different
    classes for different heads, so the heads factorise the latent state.
    """

    def __init__(self, n_words, w_levels, a_levels, b_levels, hidden=192, emb_dim=24, heads=1):
        super().__init__()
        assert heads in (1, 2) and not (heads == 2 and b_levels)
        self.heads = heads
        self.n_words = n_words                                  # id n_words = OOV, n_words+1 = padding
        self.gw = [Grid(w_levels) for _ in range(heads)]
        self.ga = [Grid(a_levels) for _ in range(heads)]
        self.gb = Grid(b_levels) if b_levels else None
        dw, da = self.gw[0].d, self.ga[0].d
        self.word = nn.ModuleList([nn.Embedding(n_words + 2, dw) for _ in range(heads)])
        for e in self.word:
            nn.init.normal_(e.weight, std=0.3)
        self.oov = nn.ParameterList([nn.Parameter(torch.zeros(dw)) for _ in range(heads)])
        self.lift = nn.ModuleList([nn.Sequential(nn.Linear(dw, emb_dim), nn.SiLU()) for _ in range(heads)])
        self.fa = nn.ModuleList([mlp(emb_dim + da, hidden, 2 * da) for _ in range(heads)])
        self.a0 = nn.ParameterList([nn.Parameter(torch.zeros(da)) for _ in range(heads)])
        if self.gb:
            self.fb = mlp(da + self.gb.d, hidden, 2 * self.gb.d)
            self.b0 = nn.Parameter(torch.zeros(self.gb.d))
        self.read = mlp(self.gb.d if self.gb else da * heads, 96, 1)

    noise = 0.0

    def to(self, device):
        super().to(device)
        for g in self.gw + self.ga + ([self.gb] if self.gb else []):
            g.to(device)
        return self

    # --- one recurrent step on already-quantised inputs (gated update, then re-quantise)
    @staticmethod
    def _gated(h, out):
        z, n = out.chunk(2, -1)
        return h + torch.sigmoid(z) * (torch.tanh(n) - h)

    def step_a(self, k, a, e):
        return self.ga[k].quant(self._gated(a, self.fa[k](torch.cat([self.lift[k](e), a], -1))), self.noise)

    def step_b(self, b, a_new):
        return self.gb.quant(self._gated(b, self.fb(torch.cat([a_new, b], -1))), self.noise)

    def word_vec(self, k, ids):
        """Quantised word-class vector of head k; OOV has its own free vector (class C)."""
        e = self.gw[k].quant(torch.tanh(self.word[k](ids)), self.noise)
        is_oov = (ids == self.n_words).unsqueeze(-1)
        return torch.where(is_oov, self.oov[k].expand_as(e), e)

    def forward(self, ids, lengths):
        """ids (B, T) with padding id n_words+1; returns logits (B,)."""
        B, T = ids.shape
        a = [self.ga[k].quant(self.a0[k]).expand(B, -1) for k in range(self.heads)]
        b = self.gb.quant(self.b0).expand(B, -1) if self.gb else None
        e_all = [self.word_vec(k, ids) for k in range(self.heads)]
        for t in range(T):
            m = (t < lengths).unsqueeze(-1)
            for k in range(self.heads):
                a_new = self.step_a(k, a[k], e_all[k][:, t])
                if self.gb:
                    b = torch.where(m, self.step_b(b, a_new), b)
                a[k] = torch.where(m, a_new, a[k])
        return self.read(b if self.gb else torch.cat(a, -1)).squeeze(-1)

    # --- exact tables for the font
    @torch.no_grad()
    def extract(self, vocab_words, labels=("NEG", "POS")):
        noise, self.noise = self.noise, 0.0
        dev = self.a0[0].device
        ids = torch.arange(self.n_words, device=dev)
        codes, chains, n_classes = [], [], []
        names = "AB"
        for k in range(self.heads):
            C = self.gw[k].n
            n_classes.append(C)
            codes.append(self.gw[k].code(self.gw[k].quant(torch.tanh(self.word[k](ids)))).tolist())
            e_cls = torch.cat([self.gw[k].points(), self.oov[k].unsqueeze(0)], 0)        # (C+1, dw)
            pa = self.ga[k].points()
            SA = self.ga[k].n
            a_in = pa.unsqueeze(1).expand(SA, C + 1, -1).reshape(-1, pa.shape[1])
            e_in = e_cls.unsqueeze(0).expand(SA, C + 1, -1).reshape(-1, e_cls.shape[1])
            ta = self.ga[k].code(self.step_a(k, a_in, e_in)).reshape(SA, C + 1).tolist()
            chains.append({"name": names[k], "n_states": SA,
                           "init": int(self.ga[k].code(self.ga[k].quant(self.a0[k]))),
                           "src": "W%d" % k, "table": ta})
        vocab = {w: [int(codes[k][i]) for k in range(self.heads)] for i, w in enumerate(vocab_words)}
        pa = self.ga[0].points()
        if self.gb:
            pb = self.gb.points()
            SA, SB = self.ga[0].n, self.gb.n
            b_in = pb.unsqueeze(1).expand(SB, SA, -1).reshape(-1, self.gb.d)
            a_new = pa.unsqueeze(0).expand(SB, SA, -1).reshape(-1, self.ga[0].d)
            tb = self.gb.code(self.step_b(b_in, a_new)).reshape(SB, SA).tolist()
            chains.append({"name": "B", "n_states": SB, "init": int(self.gb.code(self.gb.quant(self.b0))),
                           "src": "A", "table": tb})
            readout = {"inputs": ["B"], "table": (self.read(pb).squeeze(-1) > 0).long().tolist()}
        elif self.heads == 1:
            readout = {"inputs": ["A"], "table": (self.read(pa).squeeze(-1) > 0).long().tolist()}
        else:
            pb = self.ga[1].points()
            S1, S2 = pa.shape[0], pb.shape[0]
            joint = torch.cat([pa.unsqueeze(1).expand(S1, S2, -1), pb.unsqueeze(0).expand(S1, S2, -1)], -1)
            readout = {"inputs": ["A", "B"], "table": (self.read(joint).squeeze(-1) > 0).long().tolist()}
        readout["labels"] = list(labels)
        self.noise = noise
        return {"vocab": vocab, "n_classes": n_classes, "chains": chains, "readout": readout}


# --------------------------------------------------------------------------- data

def build_vocab(train_texts, pool_texts, size, min_count=2):
    c_tr = collections.Counter(w for t in train_texts for w in t)
    c_pool = collections.Counter(w for t in pool_texts for w in t)
    score = collections.Counter()
    for w, n in c_tr.items():
        score[w] += 30 * n
    for w, n in c_pool.items():
        score[w] += n
    words = [w for w, s in score.most_common() if (c_tr[w] + c_pool[w]) >= min_count and len(w) <= 24]
    return words[:size]


def encode(token_lists, w2i, n_words, max_len):
    out = np.full((len(token_lists), max_len), n_words + 1, dtype=np.int32)
    lens = np.zeros(len(token_lists), dtype=np.int32)
    for i, toks in enumerate(token_lists):
        toks = toks[:max_len]
        lens[i] = len(toks)
        out[i, :len(toks)] = [w2i.get(w, n_words) for w in toks]
    return out, lens


def table_predict(spec, ids, lens, n_words):
    """Run the extracted tables on encoded id arrays (vectorised over examples)."""
    chains = spec["chains"]
    names = [c["name"] for c in chains]
    n_ch = len(spec["n_classes"])
    cls_of = [np.array(spec["_class_of_id"][k] + [spec["n_classes"][k]] * 2) for k in range(n_ch)]
    cls = [c[ids] for c in cls_of]
    tabs = [np.array(ch["table"]) for ch in chains]
    N, T = ids.shape
    states = [np.full(N, ch["init"]) for ch in chains]
    for t in range(T):
        m = t < lens
        new = list(states)
        for i, ch in enumerate(chains):
            src = ch["src"]
            x = cls[int(src[1:])][:, t] if src[0] == "W" else new[names.index(src)]
            new[i] = tabs[i][states[i], x]
        states = [np.where(m, n, s) for n, s in zip(new, states)]
    r = np.array(spec["readout"]["table"])
    idx = tuple(states[names.index(n)] for n in spec["readout"]["inputs"])
    return r[idx], states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--w-levels", default="4,4,4,4")
    ap.add_argument("--a-levels", default="8,4,4")
    ap.add_argument("--b-levels", default="0", help="grid of an optional second head stacked on A (heads=1 only)")
    ap.add_argument("--heads", type=int, default=1, help="parallel heads, each with its own word classes")
    ap.add_argument("--vocab", type=int, default=12000)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps-per-epoch", type=int, default=600)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--pool", type=int, default=0, help="number of teacher-labelled IMDb sentences to use")
    ap.add_argument("--pool-frac", type=float, default=0.5, help="share of each batch drawn from the pool")
    ap.add_argument("--teacher-weight", type=float, default=0.5)
    ap.add_argument("--word-dropout", type=float, default=0.03)
    ap.add_argument("--noise", type=float, default=1.0, help="dither amplitude in grid steps (1 = stochastic rounding)")
    ap.add_argument("--noise-hold", type=float, default=0.5, help="fraction of training with full dither")
    ap.add_argument("--noise-end", type=float, default=0.8, help="fraction of training after which rounding is exact")
    ap.add_argument("--max-len", type=int, default=56)
    ap.add_argument("--diagnostic-no-tables", action="store_true",
                    help="ceiling experiments with near-continuous grids: evaluate the network, extract nothing")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out_dir = os.path.join(ROOT, "runs", a.name)
    os.makedirs(out_dir, exist_ok=True)
    lv = lambda s: [int(x) for x in s.split(",")] if s and s != "0" else None

    train, dev, _test, info = load_splits()          # the test split is never read here
    tr_tok = [tokenize(t) for t, _ in train]
    dev_tok = [tokenize(t) for t, _ in dev]
    y_tr = np.array([y for _, y in train], dtype=np.float32)
    y_dev = np.array([y for _, y in dev])

    pool_tok, p_pool, p_train = [], None, None
    dpath = os.path.join(DATA, "distill.npz")
    if a.pool or a.teacher_weight > 0:
        z = np.load(dpath, allow_pickle=True)
        p_train = z["p_train"].astype(np.float32)
        assert len(p_train) == len(train)
        if a.pool:
            rng = np.random.RandomState(1234)
            pool_all = z["pool"]                      # NpzFile decompresses on every access
            sel = rng.permutation(len(pool_all))[:a.pool]
            pool_tok = [tokenize(pool_all[i]) for i in sel]
            p_pool = z["p_pool"][sel].astype(np.float32)
            del pool_all

    words = build_vocab(tr_tok, pool_tok, a.vocab)
    w2i = {w: i for i, w in enumerate(words)}
    V = len(words)
    X_tr, L_tr = encode(tr_tok, w2i, V, a.max_len)
    X_dev, L_dev = encode(dev_tok, w2i, V, a.max_len)
    dev_oov = float(np.mean([w not in w2i for t in dev_tok for w in t]))
    if a.pool:
        X_pool, L_pool = encode(pool_tok, w2i, V, a.max_len)
    print(json.dumps({"vocab": V, "dev_token_oov_rate": round(dev_oov, 4), "train": len(train),
                      "pool": len(pool_tok)}), flush=True)

    # targets: hard label mixed with the teacher probability on SST phrases
    tw = a.teacher_weight if p_train is not None else 0.0
    tgt_tr = (1 - tw) * y_tr + tw * p_train if tw > 0 else y_tr

    device = torch.device(a.device)
    model = FsqRnn(V, lv(a.w_levels), lv(a.a_levels), lv(a.b_levels), hidden=a.hidden, heads=a.heads).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.epochs * a.steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.1)
    bce = nn.BCEWithLogitsLoss()

    def sorter(L):
        return np.lexsort((np.random.rand(len(L)), L))

    order_tr = sorter(L_tr)
    order_pool = sorter(L_pool) if a.pool else None

    def batch_from(X, L, tgt, n, order):
        """Length-bucketed batch: a contiguous block of the length-sorted index."""
        start = np.random.randint(0, max(1, len(order) - n))
        idx = order[start:start + n]
        return X[idx], L[idx], tgt[idx]

    best = {"dev_acc": 0.0}
    log = open(os.path.join(out_dir, "log.jsonl"), "w")
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        frac = ep / max(1, a.epochs - 1)
        model.noise = a.noise * float(np.clip((a.noise_end - frac) / max(1e-6, a.noise_end - a.noise_hold), 0, 1))
        ep_noise = model.noise
        tot, cnt = 0.0, 0
        for _ in range(a.steps_per_epoch):
            parts = []
            if a.pool:
                n_pool = int(a.batch * a.pool_frac)
                parts.append(batch_from(X_tr, L_tr, tgt_tr, a.batch - n_pool, order_tr))
                parts.append(batch_from(X_pool, L_pool, p_pool, n_pool, order_pool))
            else:
                parts.append(batch_from(X_tr, L_tr, tgt_tr, a.batch, order_tr))
            loss = 0.0
            for x, l, t in parts:           # each part is length-bucketed, so run them separately
                T = int(l.max())
                x = torch.from_numpy(x[:, :T]).long().to(device)
                l = torch.from_numpy(l).to(device)
                t = torch.from_numpy(t).to(device)
                if a.word_dropout > 0:
                    drop = (torch.rand(x.shape, device=device) < a.word_dropout) & (x < V)
                    x = torch.where(drop, torch.full_like(x, V), x)
                loss = loss + bce(model(x, l), t) * (len(t) / a.batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.detach())
            cnt += 1
        model.eval()
        with torch.no_grad():                 # the network itself with exact rounding
            model.noise = 0.0
            net = (model(torch.from_numpy(X_dev).long().to(device), torch.from_numpy(L_dev).to(device)) > 0)
            net = net.cpu().numpy().astype(int)
        if a.diagnostic_no_tables:            # grids too large to enumerate: report the network only
            rec = {"epoch": ep, "loss": round(tot / cnt, 4), "dev_acc": round(float(np.mean(net == y_dev)), 4),
                   "noise": round(ep_noise, 3), "elapsed_s": round(time.time() - t0, 1)}
            print(json.dumps(rec), flush=True)
            if rec["dev_acc"] > best["dev_acc"]:
                best = dict(rec)
            continue
        spec = model.extract(words)
        spec["_class_of_id"] = [[spec["vocab"][w][k] for w in words] for k in range(len(spec["n_classes"]))]
        pred, _ = table_predict(spec, X_dev, L_dev, V)
        dev_acc = float(np.mean(pred == y_dev))
        net_table = float(np.mean(net == pred))
        sub = np.random.RandomState(0).permutation(len(X_tr))[:8000]
        ptr, _ = table_predict(spec, X_tr[sub], L_tr[sub], V)
        tr_acc = float(np.mean(ptr == y_tr[sub]))
        used = [len(set(c)) for c in spec["_class_of_id"]]
        rec = {"epoch": ep, "loss": round(tot / cnt, 4), "dev_acc": round(dev_acc, 4),
               "net_vs_tables_agreement": round(net_table, 4),
               "train_acc_tables": round(tr_acc, 4), "word_classes_used": used, "noise": round(ep_noise, 3),
               "elapsed_s": round(time.time() - t0, 1)}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if dev_acc > best["dev_acc"]:
            best = dict(rec)
            keep = {k: v for k, v in spec.items() if not k.startswith("_")}
            keep["meta"] = {"args": vars(a), "dev_acc": dev_acc, "epoch": ep, "vocab_size": V,
                            "net_vs_tables_agreement_dev": net_table,
                            "grids": {"W": lv(a.w_levels), "A": lv(a.a_levels), "B": lv(a.b_levels)}}
            with open(os.path.join(out_dir, "spec.json"), "w") as f:
                json.dump(keep, f)
            torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    print("BEST", json.dumps(best), flush=True)
    with open(os.path.join(out_dir, "best.json"), "w") as f:
        json.dump(best, f)


if __name__ == "__main__":
    main()

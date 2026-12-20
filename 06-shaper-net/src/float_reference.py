# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Upper reference that can NOT be put into a font: an ordinary float GRU student.

Same data, same teacher labels, same vocabulary as the discrete model, but 64-d word
vectors and a 128-d real-valued hidden state. It shows how much accuracy the discrete
bottleneck (256 word classes, a few hundred states) costs.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn

from data import DATA, load_splits
from refmodel import tokenize
from train import ROOT, build_vocab, encode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=16000)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps-per-epoch", type=int, default=500)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "float_reference.json"))
    ap.add_argument("--eval-test", action="store_true", help="also report the test split (final run only)")
    a = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    train, dev, test, _ = load_splits()
    tr_tok = [tokenize(t) for t, _ in train]
    y_tr = np.array([y for _, y in train], dtype=np.float32)
    z = np.load(os.path.join(DATA, "distill.npz"), allow_pickle=True)
    pool_all = z["pool"]
    sel = np.random.RandomState(1234).permutation(len(pool_all))
    pool_tok = [tokenize(pool_all[i]) for i in sel]
    p_pool = z["p_pool"][sel].astype(np.float32)
    tgt_tr = 0.5 * y_tr + 0.5 * z["p_train"].astype(np.float32)
    words = build_vocab(tr_tok, pool_tok, a.vocab)
    w2i = {w: i for i, w in enumerate(words)}
    V = len(words)
    sets = {"train": encode(tr_tok, w2i, V, 56), "pool": encode(pool_tok, w2i, V, 56)}
    evals = {"dev": dev}
    if a.eval_test:
        evals["test"] = test
    enc = {k: encode([tokenize(t) for t, _ in v], w2i, V, 56) for k, v in evals.items()}

    emb = nn.Embedding(V + 2, a.emb, padding_idx=V + 1)
    gru = nn.GRU(a.emb, a.hidden, batch_first=True)
    out = nn.Linear(a.hidden, 1)
    params = list(emb.parameters()) + list(gru.parameters()) + list(out.parameters())
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=a.epochs * a.steps_per_epoch)
    bce = nn.BCEWithLogitsLoss()

    def forward(x, l):
        h, _ = gru(emb(x))
        last = h[torch.arange(len(l)), (l - 1).clamp_min(0)]
        return out(last).squeeze(-1)

    def batch(name, tgt, n):
        X, L = sets[name]
        idx = np.random.randint(0, len(X), n)
        T = int(L[idx].max())
        return torch.from_numpy(X[idx][:, :T]).long(), torch.from_numpy(L[idx]).long(), torch.from_numpy(tgt[idx])

    best = {"dev": 0.0}
    for ep in range(a.epochs):
        for _ in range(a.steps_per_epoch):
            loss = 0.0
            for name, tgt in (("train", tgt_tr), ("pool", p_pool)):
                x, l, t = batch(name, tgt, a.batch // 2)
                loss = loss + 0.5 * bce(forward(x, l), t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
        with torch.no_grad():
            accs = {}
            for k, (X, L) in enc.items():
                p = forward(torch.from_numpy(X).long(), torch.from_numpy(L).long()) > 0
                accs[k] = float(np.mean(p.numpy().astype(int) == np.array([y for _, y in evals[k]])))
        print(json.dumps({"epoch": ep, **accs}), flush=True)
        if accs["dev"] > best["dev"]:
            best = dict(accs, epoch=ep)
    best["model"] = "float GRU, %d-d embeddings, %d-d hidden state, vocab %d" % (a.emb, a.hidden, V)
    with open(a.out, "w") as f:
        json.dump(best, f, indent=1)
    print("BEST", json.dumps(best))


if __name__ == "__main__":
    main()

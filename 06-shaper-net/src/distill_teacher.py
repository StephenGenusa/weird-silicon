# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Label unlabelled movie-review sentences with a fine-tuned transformer teacher.

The teacher only ever sees SST-2 *training* data during its own fine-tuning and is
checked here on the dev split. Its soft labels on IMDb sentences (a different source
than SST) become extra training signal for the tiny discrete student that ends up in
the font. Held-out dev / test sentences are removed from the pool by exact match.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data import DATA, imdb_sentences, load_splits

@torch.no_grad()
def teacher_probs(model, tok, texts, device, batch=384, max_len=72, log_every=200):
    order = np.argsort([len(t) for t in texts])
    probs = np.zeros(len(texts), dtype=np.float32)
    t0 = time.time()
    for bi, i in enumerate(range(0, len(texts), batch)):
        idx = order[i:i + batch]
        enc = tok([texts[j].lower() for j in idx], padding=True, truncation=True, max_length=max_len,
                  return_tensors="pt").to(device)
        logits = model(**enc).logits.float()
        probs[idx] = torch.softmax(logits, -1)[:, 1].cpu().numpy()
        if bi % log_every == 0:
            print("  %d/%d  %.0f sent/s" % (i, len(texts), (i + len(idx)) / (time.time() - t0 + 1e-9)), flush=True)
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="textattack/roberta-base-SST-2")
    ap.add_argument("--out", default=os.path.join(DATA, "distill.npz"))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.teacher)
    model = AutoModelForSequenceClassification.from_pretrained(a.teacher).to(device).eval()

    train, dev, test, info = load_splits()
    p_dev = teacher_probs(model, tok, [t for t, _ in dev], device)
    dev_acc = float(np.mean((p_dev > 0.5) == np.array([y for _, y in dev])))
    print("teacher dev accuracy: %.4f" % dev_acc, flush=True)
    assert dev_acc > 0.85, "label order of the teacher is not (neg, pos)?"

    held = {t for t, _ in dev} | {t for t, _ in test}
    t0 = time.time()
    pool = [s for s in imdb_sentences() if s not in held]
    if a.limit:
        pool = pool[:a.limit]
    print("imdb sentences: %d (%.0fs)" % (len(pool), time.time() - t0), flush=True)
    p_pool = teacher_probs(model, tok, pool, device)
    p_train = teacher_probs(model, tok, [t for t, _ in train], device)
    np.savez_compressed(a.out, pool=np.array(pool, dtype=object), p_pool=p_pool, p_train=p_train,
                        meta=json.dumps({"teacher": a.teacher, "teacher_dev_acc": dev_acc,
                                         "pool": len(pool), "train": len(train)}))
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()

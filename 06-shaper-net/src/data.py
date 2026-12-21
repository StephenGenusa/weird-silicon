# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Load SST-2 and normalise it to the text a person would actually type.

Splits (no sentence is shared between them, exact duplicates are checked):
  train : GLUE SST-2 train, 67k labelled phrases cut from the *training* sentences
  dev   : 872 full sentences, used only for model selection
  test  : 1,821 full sentences of the original SST test split, touched only for final numbers
"""
import json
import os
import re

import pyarrow.parquet as pq

from refmodel import normalize_text, tokenize

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def _jsonl(name):
    with open(os.path.join(DATA, name)) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_splits():
    tr = pq.read_table(os.path.join(DATA, "glue_sst2_train.parquet")).to_pylist()
    train = [(normalize_text(r["sentence"]), int(r["label"])) for r in tr]
    dev = [(normalize_text(r["text"]), int(r["label"])) for r in _jsonl("setfit_sst2_dev.jsonl")]
    test = [(normalize_text(r["text"]), int(r["label"])) for r in _jsonl("setfit_sst2_test.jsonl")]
    train = [(t, y) for t, y in train if t]
    held = {t for t, _ in dev} | {t for t, _ in test}
    n_before = len(train)
    train = [(t, y) for t, y in train if t not in held]
    info = {
        "train": len(train), "dev": len(dev), "test": len(test),
        "train_removed_exact_duplicates_of_heldout": n_before - len(train),
        "dev_test_overlap": len({t for t, _ in dev} & {t for t, _ in test}),
    }
    return train, dev, test, info


SPLIT_RE = re.compile(r"(?<=[.!?])[\"')]*\s+")


def imdb_sentences(min_words=3, max_words=45):
    seen, out = set(), []
    for name in ("imdb_unsupervised.parquet", "imdb_train.parquet", "imdb_test.parquet"):
        col = pq.read_table(os.path.join(DATA, name), columns=["text"]).column("text").to_pylist()
        for review in col:
            review = review.replace("<br />", " ")
            for s in SPLIT_RE.split(review):
                s = normalize_text(s)
                if not s or s in seen:
                    continue
                n = len(tokenize(s))
                if min_words <= n <= max_words:
                    seen.add(s)
                    out.append(s)
    return out


def raw_heldout():
    """Held-out sentences exactly as stored in the dataset files (treebank tokenisation, accents)."""
    return {"dev": [r["text"] for r in _jsonl("setfit_sst2_dev.jsonl")],
            "test": [r["text"] for r in _jsonl("setfit_sst2_test.jsonl")]}


if __name__ == "__main__":
    train, dev, test, info = load_splits()
    print(json.dumps(info, indent=1))
    for t, y in dev[:6] + test[:6]:
        print(y, t)

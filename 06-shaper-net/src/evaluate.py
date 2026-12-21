# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Held-out accuracy of the trained state machine against baselines, controls, ablations.

Everything here runs the reference semantics (refmodel.py); the same numbers are
re-measured through the real shapers by verify_harfbuzz.py / verify_coretext.py.
"""
import argparse
import copy
import json
import math
import os
import random

import numpy as np

from baselines import run_baselines
from data import DATA, load_splits
from randspec import random_like
from refmodel import is_channel, load_spec, tokenize


def class_tuples(spec, token_lists):
    oov = tuple(spec["n_classes"])
    vocab = spec["vocab"]
    return [[tuple(vocab[w]) if w in vocab else oov for w in toks] for toks in token_lists]


def final_states(spec, tuple_lists):
    """Final state tuple of the readout heads for each example; None when it has no word."""
    chains = spec["chains"]
    names = [c["name"] for c in chains]
    plan = []
    for i, ch in enumerate(chains):
        src = ch["src"]
        plan.append((i, ch["table"], True, int(src[1:])) if is_channel(src)
                    else (i, ch["table"], False, names.index(src)))
    r_idx = [names.index(n) for n in spec["readout"]["inputs"]]
    init = [ch["init"] for ch in chains]
    out = []
    for seq in tuple_lists:
        if not seq:
            out.append(None)
            continue
        state = list(init)
        for cls in seq:
            new = list(state)
            for i, table, from_word, j in plan:
                new[i] = table[state[i]][cls[j] if from_word else new[j]]
            state = new
        out.append(tuple(state[i] for i in r_idx))
    return out


def labels_from_states(spec, states, default):
    t = spec["readout"]["table"]
    out = []
    for st in states:
        if st is None:
            out.append(default)
            continue
        v = t
        for x in st:
            v = v[x]
        out.append(v)
    return np.array(out)


def predict_all(spec, token_lists, default=1):
    return labels_from_states(spec, final_states(spec, class_tuples(spec, token_lists)), default)


def accuracy(spec, token_lists, gold, default=1):
    return float(np.mean(predict_all(spec, token_lists, default) == np.asarray(gold)))


def fit_readout(spec, token_lists, gold, default=1):
    """Best possible readout for fixed transitions: majority label per final state (pair)."""
    states = final_states(spec, class_tuples(spec, token_lists))
    names = [c["name"] for c in spec["chains"]]
    dims = [spec["chains"][names.index(n)]["n_states"] for n in spec["readout"]["inputs"]]
    pos = np.zeros(dims)
    tot = np.zeros(dims)
    for st, y in zip(states, gold):
        if st is not None:
            pos[st] += y
            tot[st] += 1
    table = np.where(tot == 0, default, (pos * 2 >= tot).astype(int)).astype(int)
    out = copy.deepcopy(spec)
    out["readout"]["table"] = table.tolist()
    return out


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [mid - half, mid + half]


def mcnemar_exact(ours_ok, other_ok):
    """Two-sided exact McNemar test on paired correctness vectors."""
    b = int(np.sum(ours_ok & ~other_ok))      # we are right, the other is wrong
    c = int(np.sum(~ours_ok & other_ok))
    n = b + c
    if n == 0:
        return {"ours_only_correct": b, "other_only_correct": c, "p_value": 1.0}
    k = min(b, c)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"ours_only_correct": b, "other_only_correct": c, "p_value": p}


def reachable(spec):
    """States reachable from the start under *any* word sequence (exact closure).

    Heads that depend on each other are explored jointly; independent heads separately.
    The input alphabet of a group is the set of word classes of its channel."""
    chains = spec["chains"]
    names = [c["name"] for c in chains]
    root = {}
    for ch in chains:
        root[ch["name"]] = ch["src"] if is_channel(ch["src"]) else root[ch["src"]]
    res = {}
    for channel in sorted(set(root.values())):
        members = [i for i, ch in enumerate(chains) if root[ch["name"]] == channel]
        n_in = spec["n_classes"][int(channel[1:])] + 1

        def nxt(state, c):
            new = {}
            for i in members:
                ch = chains[i]
                x = c if is_channel(ch["src"]) else new[names.index(ch["src"])]
                new[i] = ch["table"][state[i]][x]
            return new

        start = {i: chains[i]["init"] for i in members}
        seen, todo = set(), []
        for c in range(n_in):
            st = nxt(start, c)
            key = tuple(st[i] for i in members)
            if key not in seen:
                seen.add(key)
                todo.append(st)
        while todo:
            st = todo.pop()
            for c in range(n_in):
                st2 = nxt(st, c)
                key = tuple(st2[i] for i in members)
                if key not in seen:
                    seen.add(key)
                    todo.append(st2)
        for pos, i in enumerate(members):
            res[names[i]] = len({k[pos] for k in seen})
        if len(members) > 1:
            res["joint_" + "".join(names[i] for i in members)] = len(seen)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--control-spec-out", default="", help="write the random-table control spec here")
    ap.add_argument("--teacher-baseline", action="store_true")
    a = ap.parse_args()
    spec = load_spec(a.spec)
    train, dev, test, info = load_splits()
    tok = {"train": [tokenize(t) for t, _ in train], "dev": [tokenize(t) for t, _ in dev],
           "test": [tokenize(t) for t, _ in test]}
    gold = {"train": [y for _, y in train], "dev": [y for _, y in dev], "test": [y for _, y in test]}
    maj = int(np.mean(gold["train"]) >= 0.5)
    res = {"data": info}

    # ---- the trained machine
    res["shapernet_trained"] = {k: accuracy(spec, tok[k], gold[k], maj) for k in ("train", "dev", "test")}
    vocab = spec["vocab"]
    res["vocabulary"] = {
        "words": len(vocab), "word_channels": len(spec["n_classes"]),
        "word_classes_per_channel": spec["n_classes"],
        "word_classes_used_per_channel": [len({v[k] for v in vocab.values()}) for k in range(len(spec["n_classes"]))],
        "distinct_word_class_tuples": len({tuple(v) for v in vocab.values()}),
        "token_oov_rate": {k: float(np.mean([w not in vocab for t in tok[k] for w in t])) for k in ("dev", "test")},
        "type_oov_rate_test": float(np.mean([w not in vocab for w in {w for t in tok["test"] for w in t}])),
    }
    res["state_machine"] = {
        "heads": [{"name": ch["name"], "states": ch["n_states"], "reads": ch["src"],
                   "table_entries": ch["n_states"] * len(ch["table"][0])} for ch in spec["chains"]],
        "readout_inputs": spec["readout"]["inputs"],
        "joint_state_space": int(np.prod([ch["n_states"] for ch in spec["chains"]])),
        "reachable_states": reachable(spec),
    }

    # ---- order sensitivity: same words, shuffled order
    rng = random.Random(0)
    shuf = []
    for _ in range(5):
        toks = [rng.sample(t, len(t)) for t in tok["test"]]
        shuf.append(accuracy(spec, toks, gold["test"], maj))
    fs_a = final_states(spec, class_tuples(spec, tok["test"]))
    rng = random.Random(1)
    fs_b = final_states(spec, class_tuples(spec, [rng.sample(t, len(t)) for t in tok["test"]]))
    la, lb = labels_from_states(spec, fs_a, maj), labels_from_states(spec, fs_b, maj)
    res["order_ablation_test"] = {
        "accuracy_original_order": res["shapernet_trained"]["test"],
        "accuracy_shuffled_words_mean_of_5": float(np.mean(shuf)),
        "accuracy_shuffled_words_runs": shuf,
        "final_state_changes_when_shuffled_pct": float(100 * np.mean([x != y for x, y in zip(fs_a, fs_b)])),
        "label_changes_when_shuffled_pct": float(100 * np.mean(la != lb)),
    }

    # ---- controls with identical shape (same vocabulary, same number of classes / states / rules)
    ctrl = {"untrained_random_tables": [], "random_tables_trained_readout": [],
            "trained_word_classes_random_transitions_trained_readout": [],
            "random_word_classes_trained_transitions_trained_readout": []}
    first_random = None
    for seed in range(5):
        rs = random_like(spec, seed=1000 + seed)
        if first_random is None:
            first_random = rs
        ctrl["untrained_random_tables"].append(
            {k: accuracy(rs, tok[k], gold[k], maj) for k in ("dev", "test")})
        fr = fit_readout(rs, tok["train"], gold["train"], maj)
        ctrl["random_tables_trained_readout"].append(
            {k: accuracy(fr, tok[k], gold[k], maj) for k in ("dev", "test")})
        mix = copy.deepcopy(rs)
        mix["vocab"] = copy.deepcopy(vocab)
        mix = fit_readout(mix, tok["train"], gold["train"], maj)
        ctrl["trained_word_classes_random_transitions_trained_readout"].append(
            {k: accuracy(mix, tok[k], gold[k], maj) for k in ("dev", "test")})
        mix2 = copy.deepcopy(spec)
        mix2["vocab"] = copy.deepcopy(rs["vocab"])
        mix2 = fit_readout(mix2, tok["train"], gold["train"], maj)
        ctrl["random_word_classes_trained_transitions_trained_readout"].append(
            {k: accuracy(mix2, tok[k], gold[k], maj) for k in ("dev", "test")})
    res["controls_same_shape"] = {
        k: {"test_mean": float(np.mean([x["test"] for x in v])), "test_min": float(np.min([x["test"] for x in v])),
            "test_max": float(np.max([x["test"] for x in v])), "dev_mean": float(np.mean([x["dev"] for x in v])),
            "seeds": len(v)} for k, v in ctrl.items()}
    if a.control_spec_out:
        with open(a.control_spec_out, "w") as f:
            json.dump(first_random, f)

    # ---- trivial baselines
    extra = None
    if a.teacher_baseline and os.path.exists(os.path.join(DATA, "distill.npz")):
        z = np.load(os.path.join(DATA, "distill.npz"), allow_pickle=True)
        pool_all = z["pool"]
        n = int(spec.get("meta", {}).get("args", {}).get("pool", 0)) or len(pool_all)
        sel = np.random.RandomState(1234).permutation(len(pool_all))[:n]
        extra = ([pool_all[i] for i in sel], z["p_pool"][sel])
        res["teacher"] = json.loads(str(z["meta"]))
    res["baselines"], bpred = run_baselines(train, {"dev": dev, "test": test}, restrict_vocab=set(vocab),
                                            extra_train=extra)

    # ---- paired significance on the test split
    g = np.asarray(gold["test"])
    ours_ok = predict_all(spec, tok["test"], maj) == g
    res["test_confidence"] = {
        "n": int(len(g)), "correct": int(ours_ok.sum()),
        "accuracy_wilson95": wilson(int(ours_ok.sum()), len(g)),
        "mcnemar_vs": {name: mcnemar_exact(ours_ok, np.asarray(p) == g) for name, p in bpred.items()},
    }

    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    t = res["shapernet_trained"]
    print("ShaperNet (reference): dev %.4f  test %.4f" % (t["dev"], t["test"]))
    for k, v in res["baselines"].items():
        if not k.startswith("_"):
            print("  baseline %-40s dev %.4f  test %.4f" % (k, v["dev"], v["test"]))
    for k, v in res["controls_same_shape"].items():
        print("  control  %-58s test %.4f" % (k, v["test_mean"]))
    print("  shuffled word order: test %.4f" % res["order_ablation_test"]["accuracy_shuffled_words_mean_of_5"])


if __name__ == "__main__":
    main()

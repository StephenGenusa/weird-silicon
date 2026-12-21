# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Random (untrained) spec with the same shape as a trained one: the control font."""
import random

from refmodel import is_channel, upgrade_spec


def random_like(spec, seed=0):
    """Random tables with exactly the shape (vocabulary, classes, heads, states) of `spec`."""
    spec = upgrade_spec(spec)
    rng = random.Random(seed)
    n_classes = list(spec["n_classes"])
    vocab = {w: [rng.randrange(c) for c in n_classes] for w in sorted(spec["vocab"])}
    sizes = {}
    chains = []
    for ch in spec["chains"]:
        S = ch["n_states"]
        n_in = n_classes[int(ch["src"][1:])] + 1 if is_channel(ch["src"]) else sizes[ch["src"]]
        table = [[rng.randrange(S) for _ in range(n_in)] for _ in range(S)]
        chains.append({"name": ch["name"], "n_states": S, "init": rng.randrange(S), "src": ch["src"],
                       "table": table})
        sizes[ch["name"]] = S
    labels = list(spec["readout"]["labels"])
    inputs = list(spec["readout"]["inputs"])

    def rand_table(dims):
        if not dims:
            return rng.randrange(len(labels))
        return [rand_table(dims[1:]) for _ in range(dims[0])]

    readout = {"labels": labels, "inputs": inputs, "table": rand_table([sizes[n] for n in inputs])}
    return {"vocab": vocab, "n_classes": n_classes, "chains": chains, "readout": readout}


def random_spec(vocab_words, n_classes, chain_shapes, labels=("NEG", "POS"), seed=0):
    """Single-channel convenience form. chain_shapes: list of (name, n_states, src)."""
    shape = {"vocab": {w: [0] for w in vocab_words}, "n_classes": [n_classes],
             "chains": [{"name": n, "n_states": S, "src": "W0" if src == "W" else src} for n, S, src in chain_shapes],
             "readout": {"labels": list(labels), "inputs": [chain_shapes[-1][0]]}}
    return random_like(shape, seed)

# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Verify a compiled ShaperNet font against the Python reference using HarfBuzz.

For every held-out sentence the text "<sentence> =>" is shaped with
  * the stock `hb-shape` command line tool, and
  * the HarfBuzz library in-process (uharfbuzz),
and the *complete* glyph sequence (visible letters, every hidden word-class and state
carrier, and the final badge) is compared with the sequence predicted by the reference
model. Accuracy is computed from the badge glyph that the shaper actually produced.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import uharfbuzz as uhb

from data import load_splits, raw_heldout
from hb import Shaper, hb_shape_cli
from refmodel import TRIGGER, expected_glyphs, load_spec, predict


def variants(text):
    """Surface variations of the same sentence used to stress the shaper (parity only).

    The verification scripts add a fifth variant: the raw dataset string (treebank
    tokenisation, accented letters) followed by the trigger."""
    return [
        text + " " + TRIGGER,
        text.upper() + TRIGGER,
        text.title().replace("'", "\u2019") + "   " + TRIGGER,
        "(" + text.replace(" ", "  ") + ")" + TRIGGER + " " + text + " " + TRIGGER,
    ]


def badge_label(glyphs, labels):
    """Label index encoded by the last badge glyph, or None."""
    for g in reversed(glyphs):
        if g.startswith("badge."):
            return labels.index(g[6:])
        if g == "trig":
            return None
    return None


def run(font_path, spec, split, name, bench_seconds=2.0, raw=()):
    labels = spec["readout"]["labels"]
    texts = [t + " " + TRIGGER for t, _ in split]
    gold = [y for _, y in split]
    exp = [expected_glyphs(spec, t) for t in texts]
    ref_pred = [predict(spec, t) for t, _ in split]

    t0 = time.perf_counter()
    cli = hb_shape_cli(font_path, texts)
    cli_wall = time.perf_counter() - t0
    sh = Shaper(font_path)
    lib = [sh.shape(t) for t in texts]

    # in-process throughput: shaping only, font already loaded
    n_done, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < bench_seconds:
        for t in texts:
            buf = uhb.Buffer()
            buf.add_str(t)
            buf.guess_segment_properties()
            uhb.shape(sh.font, buf, {})
        n_done += len(texts)
    dt = time.perf_counter() - t0

    def stats(got):
        seq_ok = sum(g == e for g, e in zip(got, exp))
        pred = [badge_label(g, labels) for g in got]
        lab_ok = sum(p == r for p, r in zip(pred, ref_pred))
        acc = sum(p == y for p, y in zip(pred, gold)) / len(gold)
        return {"exact_glyph_sequence_match": seq_ok, "label_match_with_reference": lab_ok,
                "n": len(got), "agreement_pct": 100.0 * seq_ok / len(got), "accuracy_from_shaper": acc,
                "no_badge": sum(p is None for p in pred)}

    # stress variants: parity only
    vtexts = [v for t, _ in split for v in variants(t)] + [t + " " + TRIGGER for t in raw]
    vexp = [expected_glyphs(spec, t) for t in vtexts]
    vcli = hb_shape_cli(font_path, vtexts)
    v_ok = sum(g == e for g, e in zip(vcli, vexp))

    chars = sum(len(t) for t in texts)
    return {
        "split": name, "n": len(texts),
        "reference_accuracy": sum(p == y for p, y in zip(ref_pred, gold)) / len(gold),
        "hb_shape_cli": stats(cli),
        "harfbuzz_lib": stats(lib),
        "stress_variants": {"n": len(vtexts), "exact_glyph_sequence_match": v_ok,
                            "agreement_pct": 100.0 * v_ok / len(vtexts)},
        "throughput": {
            "harfbuzz_lib_inputs_per_s": n_done / dt, "harfbuzz_lib_ms_per_input": 1000 * dt / n_done,
            "harfbuzz_lib_chars_per_s": n_done / len(texts) * chars / dt,
            "hb_shape_cli_wall_s_incl_startup": cli_wall,
            "hb_shape_cli_inputs_per_s_incl_startup": len(texts) / cli_wall,
            "avg_chars_per_input": chars / len(texts),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--splits", default="dev,test")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    spec = load_spec(a.spec)
    _train, dev, test, info = load_splits()
    data = {"dev": dev, "test": test}
    raw = raw_heldout()
    ver = subprocess.run(["hb-shape", "--version"], capture_output=True, text=True).stdout.split("\n")[0]
    res = {"font": os.path.basename(a.font), "hb_shape_version": ver,
           "uharfbuzz_harfbuzz_version": uhb.version_string(), "data": info, "splits": {}}
    ok = True
    for name in a.splits.split(","):
        r = run(a.font, spec, data[name], name, raw=raw[name])
        res["splits"][name] = r
        for k in ("hb_shape_cli", "harfbuzz_lib"):
            ok &= r[k]["exact_glyph_sequence_match"] == r[k]["n"]
        ok &= r["stress_variants"]["exact_glyph_sequence_match"] == r["stress_variants"]["n"]
        print("%s: n=%d  reference acc %.4f | hb-shape exact %d/%d acc %.4f | lib exact %d/%d | variants %d/%d | %.3f ms/input"
              % (name, r["n"], r["reference_accuracy"], r["hb_shape_cli"]["exact_glyph_sequence_match"], r["n"],
                 r["hb_shape_cli"]["accuracy_from_shaper"], r["harfbuzz_lib"]["exact_glyph_sequence_match"], r["n"],
                 r["stress_variants"]["exact_glyph_sequence_match"], r["stress_variants"]["n"],
                 r["throughput"]["harfbuzz_lib_ms_per_input"]))
    res["all_exact"] = bool(ok)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    print("HARFBUZZ PARITY:", "PASS (100.0%)" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Verify a compiled ShaperNet font inside Apple CoreText (macOS only).

Builds the Swift tool (src/verify_coretext.swift) if needed, lets CoreText shape every
held-out input, and compares the glyph names returned by CTLineGetGlyphRuns with the
reference prediction, glyph by glyph. Also renders a few inputs to PNG.
"""
import argparse
import json
import os
import subprocess
import sys

from data import load_splits, raw_heldout
from refmodel import TRIGGER, expected_glyphs, load_spec, predict
from verify_harfbuzz import badge_label, variants

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
TOOL = os.path.join(ROOT, "build", "verify_coretext")


def build_tool():
    src = os.path.join(HERE, "verify_coretext.swift")
    if not os.path.exists(TOOL) or os.path.getmtime(TOOL) < os.path.getmtime(src):
        os.makedirs(os.path.dirname(TOOL), exist_ok=True)
        subprocess.run(["swiftc", "-O", "-o", TOOL, src], check=True)


def coretext_shape(font, texts, work, png_dir=None, png_lines=(), repeat=1, size=48, wrap=0):
    os.makedirs(work, exist_ok=True)
    tin, tout = os.path.join(work, "ct_in.txt"), os.path.join(work, "ct_out.jsonl")
    with open(tin, "w") as f:
        f.write("\n".join(texts) + "\n")
    cmd = [TOOL, font, tin, tout, "--repeat", str(repeat), "--size", str(size)]
    if png_dir and png_lines:
        cmd += ["--png", png_dir, "--png-lines", ",".join(map(str, png_lines))]
    if wrap:
        cmd += ["--wrap", str(wrap)]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    summary = json.loads(out.strip().split("\n")[-1])
    with open(tout) as f:
        rows = [json.loads(l) for l in f]
    assert len(rows) == len(texts)
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--splits", default="dev,test")
    ap.add_argument("--out", default="")
    ap.add_argument("--png-dir", default="")
    ap.add_argument("--png-count", type=int, default=8)
    a = ap.parse_args()
    build_tool()
    spec = load_spec(a.spec)
    labels = spec["readout"]["labels"]
    _train, dev, test, info = load_splits()
    data = {"dev": dev, "test": test}
    raw = raw_heldout()
    work = os.path.join(ROOT, "runs", "coretext_work")
    res = {"font": os.path.basename(a.font), "splits": {}}
    ok = True
    for name in a.splits.split(","):
        split = data[name]
        texts = [t + " " + TRIGGER for t, _ in split]
        gold = [y for _, y in split]
        exp = [expected_glyphs(spec, t) for t in texts]
        ref_pred = [predict(spec, t) for t, _ in split]
        png_lines = list(range(a.png_count)) if (a.png_dir and name == "test") else []
        rows, summ = coretext_shape(a.font, texts, work, a.png_dir or None, png_lines, repeat=5)
        got = [r["glyphs"] for r in rows]
        fonts = sorted({f for r in rows for f in r["fonts"]})
        seq_ok = sum(g == e for g, e in zip(got, exp))
        pred = [badge_label(g, labels) for g in got]
        acc = sum(p == y for p, y in zip(pred, gold)) / len(gold)
        vtexts = [v for t, _ in split for v in variants(t)] + [t + " " + TRIGGER for t in raw[name]]
        vrows, _ = coretext_shape(a.font, vtexts, work)
        vexp = [expected_glyphs(spec, t) for t in vtexts]
        v_ok = sum(r["glyphs"] == e for r, e in zip(vrows, vexp))
        r = {
            "n": len(texts), "exact_glyph_sequence_match": seq_ok, "agreement_pct": 100.0 * seq_ok / len(texts),
            "label_match_with_reference": sum(p == q for p, q in zip(pred, ref_pred)),
            "accuracy_from_coretext": acc, "no_badge": sum(p is None for p in pred),
            "fonts_used_by_runs": fonts, "single_run_everywhere": all(len(x["fonts"]) == 1 for x in rows),
            "stress_variants": {"n": len(vtexts), "exact_glyph_sequence_match": v_ok,
                                "agreement_pct": 100.0 * v_ok / len(vtexts)},
            "throughput": {"inputs_per_s": summ["inputs_per_s"], "ms_per_input": summ["ms_per_input"]},
            "os": summ["os"],
        }
        if name == "test":
            # informational: what happens when a paragraph is soft-wrapped into several lines
            wrows, _ = coretext_shape(a.font, texts, work, size=32, wrap=700)
            multi = [i for i, x in enumerate(wrows) if x["lines"] > 1]
            r["soft_wrap_probe"] = {
                "column_width_pt": 700, "font_size_pt": 32,
                "paragraphs_wrapped_into_several_lines": len(multi),
                "of_those_identical_to_single_line_shaping": sum(wrows[i]["glyphs"] == exp[i] for i in multi),
                "of_those_same_badge": sum(badge_label(wrows[i]["glyphs"], labels) == pred[i] for i in multi),
                "single_line_paragraphs_identical": sum(
                    wrows[i]["glyphs"] == exp[i] for i, x in enumerate(wrows) if x["lines"] == 1),
                "single_line_paragraphs": len(wrows) - len(multi),
            }
        res["splits"][name] = r
        ok &= seq_ok == len(texts) and v_ok == len(vtexts)
        print("%s: n=%d | CoreText exact %d/%d acc %.4f | variants %d/%d | %.3f ms/input | fonts %s"
              % (name, len(texts), seq_ok, len(texts), acc, v_ok, len(vtexts), summ["ms_per_input"], fonts))
        if png_lines:
            res["png"] = [{"file": "coretext_%04d.png" % i, "text": texts[i], "gold": labels[gold[i]],
                           "font_says": labels[pred[i]] if pred[i] is not None else None} for i in png_lines]
    res["all_exact"] = bool(ok)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    print("CORETEXT PARITY:", "PASS (100.0%)" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

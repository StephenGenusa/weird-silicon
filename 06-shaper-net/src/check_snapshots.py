# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Read the verdict badges back from browser screenshots and compare with the reference.

The demo page lists held-out sentences one per line. In a screenshot every badge is a
green (POS) or red (NEG) block; scanning the image top to bottom gives the sequence of
verdicts the browser's own shaper produced, which must equal the reference predictions.
"""
import argparse
import json
import os
import sys

from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def badge_sequence(png, min_height=6, min_pixels=40):
    img = Image.open(png).convert("RGB")
    w, h = img.size
    px = img.load()
    rows = []
    for y in range(h):
        g = r = 0
        for x in range(w):
            R, G, B = px[x, y]
            if G > R + 50 and G > B + 40:
                g += 1
            elif R > G + 90 and R > B + 90:
                r += 1
        rows.append((g, r))
    seq, y = [], 0
    while y < h:
        if rows[y][0] + rows[y][1] >= 8:
            y0, g, r = y, 0, 0
            while y < h and rows[y][0] + rows[y][1] >= 8:
                g += rows[y][0]
                r += rows[y][1]
                y += 1
            if y - y0 >= min_height and g + r >= min_pixels:
                seq.append({"label": "POS" if g > r else "NEG", "y": y0, "height": y - y0,
                            "green_px": g, "red_px": r})
        else:
            y += 1
    return seq, [w, h]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", default=os.path.join(ROOT, "demo", "examples.json"))
    ap.add_argument("--png", nargs="+", required=True)
    ap.add_argument("--textarea-lines", type=int, default=3)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    with open(a.examples) as f:
        ex = json.load(f)["examples"]
    expected = [e["reference_model"] for e in ex[:a.textarea_lines]] + [e["reference_model"] for e in ex]
    res, ok = [], True
    for png in a.png:
        seq, size = badge_sequence(png)
        got = [s["label"] for s in seq]
        match = got == expected
        ok &= match
        res.append({"png": os.path.basename(png), "image_size": size, "badges_found": len(got),
                    "badges_expected": len(expected), "sequence_matches_reference": match,
                    "got": got, "expected": expected})
        print("%s: %d badges, expected %d, sequence %s" % (os.path.basename(png), len(got), len(expected),
                                                        "MATCHES reference" if match else "DIFFERS"))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"snapshots": res, "all_match": ok}, f, indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

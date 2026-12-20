# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Generate demo/index.html: a page with zero JavaScript that shows the font at work.

The pre-filled examples are taken mechanically from the held-out test split (the first
sentences that fit on one line), not hand-picked. The gold label is printed next to each
one in the system font so that a screenshot can be compared by eye.
"""
import argparse
import html
import json
import os
import re
import shutil

from data import load_splits
from refmodel import TRIGGER, load_spec, predict

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ShaperNet: a neural network inside a font</title>
<style>
@font-face {{ font-family: "ShaperNet"; src: url("ShaperNet.otf") format("opentype"); }}
:root {{ color-scheme: light; }}
body {{ margin: 0; background: #f6f5f1; color: #1b1c1f;
       font: 16px/1.5 -apple-system, "Segoe UI", system-ui, sans-serif; }}
main {{ max-width: 1180px; margin: 0 auto; padding: 28px 28px 48px; }}
h1 {{ font-size: 26px; margin: 0 0 6px; }}
p {{ margin: 6px 0 14px; max-width: 74ch; }}
code {{ background: #e9e7df; padding: 1px 5px; border-radius: 4px; }}
textarea, .line {{ font-family: "ShaperNet", monospace; font-size: 26px; line-height: 1.6;
                 white-space: pre; overflow-x: auto; }}
textarea {{ display: block; box-sizing: border-box; width: 100%; height: 150px; padding: 14px 16px;
           border: 2px solid #1b1c1f; border-radius: 8px; background: #fff; color: #1b1c1f; resize: vertical; }}
h2 {{ font-size: 15px; text-transform: uppercase; letter-spacing: .06em; margin: 28px 0 8px; color: #5a5c63; }}
table {{ border-collapse: collapse; width: 100%; }}
td {{ padding: 5px 0; vertical-align: middle; border-top: 1px solid #dcd9cf; }}
td.gold {{ width: 92px; font-size: 13px; color: #5a5c63; white-space: nowrap; }}
td.gold b {{ color: #1b1c1f; }}
.line {{ font-size: 20px; }}
small {{ color: #5a5c63; }}
</style>
</head>
<body>
<main>
<h1>ShaperNet: the font is the model</h1>
<p>This page contains no JavaScript and no WebAssembly. The text box below is a plain
<code>&lt;textarea&gt;</code> set in <code>ShaperNet.otf</code>. Type an English sentence about a film and
finish it with <code>=&gt;</code>. The verdict badge is drawn by the font itself: a trained recurrent
network with discrete states, compiled into OpenType <code>GSUB</code> substitution rules and executed
by the text shaper of your browser or operating system.</p>
<textarea wrap="off" spellcheck="false" autocomplete="off" autocapitalize="off">{editable}</textarea>
<p><small>Each line is judged on its own. Everything typed since the previous <code>=&gt;</code> on the
same line is the input.</small></p>
<h2>Held-out test sentences (never seen in training), judged by the font</h2>
<table>
{rows}
</table>
</main>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", default=os.path.join(ROOT, "dist", "ShaperNet.otf"))
    ap.add_argument("--spec", default=os.path.join(ROOT, "dist", "ShaperNet.spec.json"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "demo"))
    ap.add_argument("--rows", type=int, default=12)
    ap.add_argument("--max-chars", type=int, default=62)
    a = ap.parse_args()
    spec = load_spec(a.spec)
    labels = spec["readout"]["labels"]
    _train, _dev, test, _ = load_splits()
    picked = [(t, y) for t, y in test if len(t) <= a.max_chars][:a.rows]
    rows, manifest = [], []
    for t, y in picked:
        rows.append('<tr><td class="gold">gold: <b>%s</b></td><td><div class="line">%s</div></td></tr>'
                    % (labels[y], html.escape(t + " " + TRIGGER)))
        manifest.append({"text": t + " " + TRIGGER, "gold": labels[y], "reference_model": labels[predict(spec, t)]})
    editable = "\n".join(t + " " + TRIGGER for t, _ in picked[:3]) + "\n"
    page = PAGE.format(editable=html.escape(editable), rows="\n".join(rows))
    assert not re.search(r"<script|javascript:|\son\w+\s*=", page, flags=re.I)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "index.html"), "w") as f:
        f.write(page)
    shutil.copyfile(a.font, os.path.join(a.out_dir, "ShaperNet.otf"))
    with open(os.path.join(a.out_dir, "examples.json"), "w") as f:
        json.dump({"source": "first %d SST test sentences with at most %d characters" % (a.rows, a.max_chars),
                   "examples": manifest}, f, indent=1)
    print("wrote", os.path.join(a.out_dir, "index.html"), "with", len(rows), "held-out examples")


if __name__ == "__main__":
    main()

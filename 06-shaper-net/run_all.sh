#!/bin/bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Rebuild the fonts from the trained tables and re-run every verification.
# Training itself is separate (see REPORT.md): src/fetch_data.sh, src/distill_teacher.py, src/train.py
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="$ROOT/.venv/bin/python"
SPEC="$ROOT/dist/ShaperNet.spec.json"
CSPEC="$ROOT/dist/ShaperNet-RandomControl.spec.json"
mkdir -p "$ROOT/metrics" "$ROOT/artifacts" "$ROOT/build"
cd "$ROOT/src"

echo "== 1. compile the trained tables into an OpenType font"
"$PY" fontc.py "$SPEC" "$ROOT/dist/ShaperNet.otf" --family "ShaperNet" 2> "$ROOT/metrics/compile.json"

echo "== 2. reference accuracy, baselines, controls (writes the random control tables)"
"$PY" evaluate.py --spec "$SPEC" --out "$ROOT/metrics/eval.json" --control-spec-out "$CSPEC" --teacher-baseline
"$PY" fontc.py "$CSPEC" "$ROOT/dist/ShaperNet-RandomControl.otf" --family "ShaperNet Random Control" 2> "$ROOT/metrics/compile_control.json"

echo "== 3. HarfBuzz: hb-shape and the library, every held-out sentence, glyph by glyph"
"$PY" verify_harfbuzz.py --font "$ROOT/dist/ShaperNet.otf" --spec "$SPEC" --out "$ROOT/metrics/harfbuzz.json"
"$PY" verify_harfbuzz.py --font "$ROOT/dist/ShaperNet-RandomControl.otf" --spec "$CSPEC" --out "$ROOT/metrics/harfbuzz_control.json"

echo "== 4. Apple CoreText: CTLineGetGlyphRuns on every held-out sentence + PNG renders"
"$PY" verify_coretext.py --font "$ROOT/dist/ShaperNet.otf" --spec "$SPEC" --out "$ROOT/metrics/coretext.json" --png-dir "$ROOT/artifacts"
"$PY" verify_coretext.py --font "$ROOT/dist/ShaperNet-RandomControl.otf" --spec "$CSPEC" --out "$ROOT/metrics/coretext_control.json"

echo "== 5. zero-JavaScript demo page, screenshots in WebKit / Chrome with scripts disabled, native text view"
"$PY" build_demo.py
"$ROOT/src/snapshot_demo.sh" > "$ROOT/metrics/snapshots.jsonl"
cat "$ROOT/metrics/snapshots.jsonl"
"$PY" check_snapshots.py --png "$ROOT/artifacts/demo_webkit_nojs.png" "$ROOT/artifacts/demo_chrome_nojs.png" \
  --out "$ROOT/metrics/snapshot_check.json"
"$PY" check_snapshots.py --png "$ROOT/artifacts/textkit_nstextview.png" "$ROOT/artifacts/harfbuzz_hbview.png" \
  --textarea-lines 0 --out "$ROOT/metrics/snapshot_check_textkit.json"

echo "== 6. structural audit (tables, OpenType Sanitizer, zero JS / WASM / SVG)"
"$PY" font_audit.py --font "$ROOT/dist/ShaperNet.otf" "$ROOT/dist/ShaperNet-RandomControl.otf" \
  --html "$ROOT/demo/index.html" --out "$ROOT/metrics/font_audit.json"

echo "== 7. merge into metrics/results.json"
"$PY" collect_results.py

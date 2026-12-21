#!/bin/bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Screenshot demo/index.html in two real browser engines with JavaScript disabled:
#   WebKit (Safari engine, text shaped by CoreText)   -> artifacts/demo_webkit_nojs.png
#   Google Chrome headless (Blink, shaped by HarfBuzz) -> artifacts/demo_chrome_nojs.png
# and an AppKit NSTextView render (the text system behind TextEdit) -> artifacts/textkit_nstextview.png
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
PAGE="$ROOT/demo/index.html"
mkdir -p "$ROOT/artifacts" "$ROOT/build"
W=${1:-1240}; H=${2:-1040}

for tool in snapshot_webkit render_textkit; do
  if [ ! -x "$ROOT/build/$tool" ] || [ "$ROOT/src/$tool.swift" -nt "$ROOT/build/$tool" ]; then
    swiftc -O -o "$ROOT/build/$tool" "$ROOT/src/$tool.swift"
  fi
done
"$ROOT/build/snapshot_webkit" "$PAGE" "$ROOT/artifacts/demo_webkit_nojs.png" "$W" "$H"
"$PY" "$ROOT/src/snapshot_chrome.py" "$PAGE" "$ROOT/artifacts/demo_chrome_nojs.png" --width "$W" --height "$H"

# the same held-out lines in a native text view
"$PY" - "$ROOT" <<'PYEOF'
import json, sys, os
root = sys.argv[1]
ex = json.load(open(os.path.join(root, "demo", "examples.json")))["examples"]
open(os.path.join(root, "build", "textkit_lines.txt"), "w").write("\n".join(e["text"] for e in ex) + "\n")
PYEOF
"$ROOT/build/render_textkit" "$ROOT/dist/ShaperNet.otf" "$ROOT/build/textkit_lines.txt" "$ROOT/artifacts/textkit_nstextview.png" 22 1100

# the same lines rendered by HarfBuzz's own hb-view (HarfBuzz shaping + Cairo drawing)
if command -v hb-view >/dev/null; then
  hb-view "$ROOT/dist/ShaperNet.otf" --text-file="$ROOT/build/textkit_lines.txt" --font-size=40 --margin=24 \
    -o "$ROOT/artifacts/harfbuzz_hbview.png" \
    && echo "{\"engine\":\"hb-view ($(hb-view --version | head -1))\",\"png\":\"$ROOT/artifacts/harfbuzz_hbview.png\"}"
fi

# 06-shaper-net

**A trained recurrent neural network compiled completely inside a standard `1.27 MiB` OpenType `.otf` font (`GSUB` ligature/context lookups). Zero JavaScript, zero WebAssembly, zero SVG, zero plugins - executed natively by HarfBuzz and Apple CoreText as a side effect of shaping text.**

[![Repo](https://img.shields.io/badge/repo-weird--silicon-38bdf8?style=flat-square)](../README.md)
[![SST-2 Test](https://img.shields.io/badge/SST--2%20test-85.83%25%20(1563%2F1821)-4ade80?style=flat-square)](#accuracy-on-unseen-sst-2-test-reviews)
[![Shaper Parity](https://img.shields.io/badge/HarfBuzz%20%2B%20CoreText-1821%2F1821%20exact-a78bfa?style=flat-square)](#cross-engine-parity--throughput)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-ef4444?style=flat-square)](../LICENSE)

---

## How It Works

OpenType fonts contain a `GSUB` table of contextual substitution rules (normally used for typographic ligatures like `fi`). Your browser or OS text shaper - HarfBuzz (Chrome, Firefox, Android, LibreOffice) or Apple CoreText (Safari, AppKit/TextKit) - evaluates these rules left-to-right every time text is laid out.

**ShaperNet** compiles a trained 2-head discrete-state recurrent sentiment classifier directly into standard `GSUB` lookups inside [`dist/ShaperNet.otf`](dist/ShaperNet.otf) (`1,328,164 B`, `878` glyphs, `779` lookups). Type an English movie review ending with `=>` and the font renders a green `POS` or red `NEG` color badge (`COLR`/`CPAL` v0 with monochrome fallback):

1. Visible letters stay intact as normal characters.
2. After the last letter of each word, `L1` appends four zero-width invisible carrier glyphs: two word-class carriers (`W0`, `W1`) and two recurrent-state carriers (`hA`, `hB`).
3. `L3` tokenizes each full word against a learned `16,000`-word vocabulary (`2 x 256` classes, `136` and `133` used, `2,203` distinct tuples) and writes its learned class into `W0`/`W1`.
4. `L4` and `L5` run two parallel 128-state recurrent heads left-to-right (`IgnoreBaseGlyphs`), computing `new_state = table[prev_state][word_class]` directly from the rewritten carrier glyph of the preceding word (`65,792` learned transition entries).
5. `L6` maps `=>` (`L2` trigger) plus the final `(hA, hB)` pair through a `128 x 128` readout table (`16,384` cells) directly into `badge.POS` or `badge.NEG`.

Only the standard `ccmp` feature is used (enabled by default in every shaper). No `<script>`, no `Wasm`, no `SVG` table, and no handwritten transition tables.

---

## Instant Verification (Mac / Linux, No GPU Required)

Test the compiled `1.27 MiB` font immediately with `hb-shape` (HarfBuzz CLI) or open [`demo/index.html`](demo/index.html) directly in any browser with JavaScript disabled:

```bash
# Run neural sentiment inference purely through HarfBuzz (outputs invisible state glyphs + badge.POS / badge.NEG)
echo "a gorgeous, witty, seductive movie. =>" | hb-shape 06-shaper-net/dist/ShaperNet.otf --no-positions --no-clusters
echo "even as lame horror flicks go, this is lame. =>" | hb-shape 06-shaper-net/dist/ShaperNet.otf --no-positions --no-clusters

# Or double-click the 4,049-byte zero-JS demo page (works with JavaScript turned completely off):
open 06-shaper-net/demo/index.html   # macOS (or xdg-open on Linux)
```

Example output from `hb-shape`:

```text
[a|w0.107|w1.221|hA.119|hB.122|space|...|m|o|v|i|e|w0.107|w1.217|hA.112|hB.112|period|space|badge.POS]
```

To re-run the full build, accuracy, parity, zero-JS snapshot, and OTS structural audit pipeline:

```bash
cd 06-shaper-net
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
./run_all.sh
```

---

## Accuracy on Unseen SST-2 Test Reviews

Evaluated on **1,821 held-out SetFit/sst2 test sentences** (never used in training or model selection; `0` dev/test overlap; `2` exact held-out duplicates removed from GLUE SST-2 train). Font numbers are parsed directly from live HarfBuzz and CoreText glyph outputs, not a Python simulator.

Training used soft labels from [`textattack/roberta-base-SST-2`](https://huggingface.co/textattack/roberta-base-SST-2) (`94.27%` dev accuracy) over `67,347` SST-2 train phrases plus `1,142,804` unlabeled [IMDb](https://huggingface.co/datasets/stanfordnlp/imdb) sentences. No teacher weights exist inside the font.

| System | dev (`872`) | test (`1,821`) | McNemar `p` vs font |
|---|---:|---:|---:|
| **`ShaperNet.otf`, measured in HarfBuzz** | `86.35%` | **`85.83%`** | n/a |
| **`ShaperNet.otf`, measured in CoreText** | `86.35%` | **`85.83%`** | n/a |
| Majority class | `50.92%` | `49.92%` | n/a |
| Handwritten keyword FSM (129 words) | `58.83%` | `59.09%` | `3.5e-80` |
| Handwritten FSM + negation (23 negators) | `59.63%` | `59.58%` | `6.6e-78` |
| Unigram Naive Bayes (SST-2 train) | `80.50%` | `82.48%` | `0.0004` |
| Unigram LogReg (SST-2 train) | `81.65%` | `81.77%` | `2.5e-06` |
| Unigram LogReg (font vocab only) | `81.54%` | `81.93%` | `6.2e-06` |
| Bigram LogReg (SST-2 train) | `82.80%` | `82.98%` | `0.0018` |
| Unigram LogReg + same teacher data | `84.29%` | `84.57%` | `0.11` |
| Float-GRU on same data (cannot fit in font) | `87.50%` | `88.03%` | not run |
| Teacher RoBERTa-base (cannot fit in font) | `94.27%` | not measured | n/a |

95% Wilson CI for `85.83%` (`1,563 / 1,821`): **`84.15% - 87.36%`**.

### Same-Shape Random Controls (5 Seeds)

Same vocabulary, class count, state count, glyph count (`878`), lookup count (`779`), and transition rule count (`66,306`):

| Control | Test Mean | Test Min..Max |
|---|---:|---:|
| All tables random (untrained) | `49.17%` | `47.61%..50.03%` |
| Random tables, trained readout only | `50.57%` | `48.76%..51.78%` |
| Trained word classes, random transitions, trained readout | `50.80%` | `49.75%..52.39%` |
| Random word classes, trained transitions, trained readout | `51.86%` | `51.40%..52.77%` |
| `ShaperNet-RandomControl.otf` (HarfBuzz & CoreText) | **`47.61%`** | n/a |

Word-order ablation: shuffling words in each test review drops accuracy from **`85.83%`** to **`81.63%`** (mean of 5 shuffles: `82.48%`, `82.21%`, `80.23%`, `81.27%`, `81.93%`), flipping the final state on `95.7%` and the output badge on `10.2%` of reviews.

---

## Cross-Engine Parity & Throughput

Full glyph-sequence identity is verified (every invisible `W0`, `W1`, `hA`, `hB` carrier glyph plus the final badge), not just the output label:

| Engine | Split | Exact Glyph Sequence Match | Stress Variants | Throughput (single-thread, M5 Pro) |
|---|---|---:|---:|---:|
| `hb-shape` CLI (HarfBuzz `15.2.0`) | dev / test | **`872/872` & `1,821/1,821`** | **`4,360/4,360` & `9,105/9,105`** | `3,691 inputs/s` (`0.271 ms`, incl. startup) |
| `uharfbuzz` lib (HarfBuzz `15.0.0`) | dev / test | **`872/872` & `1,821/1,821`** | n/a | **`8,332 inputs/s`** (`0.120 ms/input`) |
| Apple CoreText (`macOS 27.0.1`) | dev / test | **`872/872` & `1,821/1,821`** | **`4,360/4,360` & `9,105/9,105`** | `3,186 inputs/s` (`0.314 ms/input`) |

All 4 rendered screenshot checks in [`artifacts/`](artifacts/) match the reference output: WebKit (JS off, 15 badges), Chrome 159 headless (DevTools scripts disabled, 15 badges), AppKit `NSTextView` / TextKit 2 (12 badges), and `hb-view 15.2.0` (12 badges).

---

## Font Audit ([`metrics/font_audit.json`](metrics/font_audit.json))

| Property | `ShaperNet.otf` | `ShaperNet-RandomControl.otf` |
|---|---:|---:|
| File size | **`1,328,164 B` (`1.27 MiB`)** | `2,167,380 B` (`2.07 MiB`) |
| `GSUB` table size | `1,304,864 B` | `2,143,920 B` |
| `CFF ` outlines | `18,060 B` | `18,088 B` |
| Glyphs | `878` | `878` |
| `GSUB` lookups | `779` (`7` main + `772` nested) | `779` |
| Transition rules | `66,306` | `66,306` |
| Readout rules | `3,746` | `8,190` |
| Total contextual rules | `86,081` | `90,525` |
| OpenType Sanitizer (`9.2.0`) | **PASS** | **PASS** |

Tables present: `CFF `, `COLR`, `CPAL`, `GDEF`, `GSUB`, `OS/2`, `cmap`, `head`, `hhea`, `hmtx`, `maxp`, `name`, `post`. No `SVG` or `Wasm` table. Byte scan for `<script`, `javascript`, `\0asm`, `<svg`, `eval(` returns all false.

SHA-256 (`dist/ShaperNet.otf`): `8074cb12930e855c1190ff37b7161f2fe0bb6d07f73ea088a249b892a4ea181b`

---

## Honest Limits & Killed Variant B

- **Gap vs teacher-distilled bag-of-words is not statistically significant:** Unigram LogReg trained on the same teacher soft labels scores `84.57%` vs `85.83%` (`+1.26 pp`, McNemar `p = 0.11`). Significant gains hold against all SST-2-only baselines.
- **Discrete bottleneck cost:** A float GRU on the same data scores `88.03%` on test (`+2.20 pp`); teacher RoBERTa-base scores `94.27%` on dev.
- **Single visual line context:** Text shapers process each wrapped line independently. In CoreText (`700 pt` column, `32 pt` font), `1,718 / 1,821` wrapped paragraphs lost exact glyph parity (`941 / 1,718` kept the same badge), while `103 / 103` single-line paragraphs matched exactly. `demo/index.html` uses `wrap="off"`.
- **Delimiter & domain limits:** A word is tokenized only after a delimiter or `=>`; characters outside `cmap` break the font run. English movie reviews only. Tested on HarfBuzz, CoreText, WebKit, and Chrome; Firefox and Windows DirectWrite were not tested.
- **Variant B (character-level autocomplete) was killed (`NO-GO`):** A 1,024-state finite automaton (`30,720` transition rules) measured `2.92 bits/char` on unseen SST test text (barely matching a 3-gram table at `2.95`, worse than 4-gram `2.43` and 5-gram `2.13`) and looped in `12 / 12` greedy rollouts (`"the some the some..."`), so it was excluded from the font. See [`metrics/lm_feasibility.json`](metrics/lm_feasibility.json).
- **Random control file size:** `ShaperNet-RandomControl.otf` is larger in bytes because random tables have fewer repeated subtables for `fontTools` sharing and more distinct readout rows/columns; glyph, lookup, and transition rule counts are identical.
- **Font metadata note:** Recompiling `dist/ShaperNet.otf` matches except for the `head` timestamp. The prebuilt binary's internal `name` table retains the string written at build time; this repository and its source files are licensed under MITNC-1.0.

## Files

- [`dist/ShaperNet.otf`](dist/ShaperNet.otf) & [`dist/ShaperNet.spec.json`](dist/ShaperNet.spec.json) - trained OpenType neural font and exact learned tables
- [`dist/ShaperNet-RandomControl.otf`](dist/ShaperNet-RandomControl.otf) & [`dist/ShaperNet-RandomControl.spec.json`](dist/ShaperNet-RandomControl.spec.json) - same-shape untrained control font and tables
- [`demo/index.html`](demo/index.html), [`demo/ShaperNet.otf`](demo/ShaperNet.otf), [`demo/examples.json`](demo/examples.json) - `4,049`-byte zero-JavaScript browser demo
- [`artifacts/`](artifacts/) - WebKit (no JS), Chrome (no JS), AppKit `NSTextView`, `hb-view`, and CoreText screenshots
- [`metrics/`](metrics/) - raw JSON evaluation, parity, audit, and feasibility logs (`results.json`, `eval.json`, `harfbuzz.json`, `coretext.json`, `font_audit.json`, `lm_feasibility.json`)
- [`src/`](src/) - training, distillation, OpenType `GSUB` compiler (`fontc.py`), reference model (`refmodel.py`), HarfBuzz/CoreText verifiers, and audit scripts
- [`run_all.sh`](run_all.sh) & [`requirements.txt`](requirements.txt) - end-to-end rebuild and verification script

## License

License: **MITNC-1.0** (MIT + NO CLAUDE License). See the repository root [`LICENSE`](../LICENSE) and [`NOTICE`](../NOTICE).

<div align="center">

# weird-silicon

### Neural Networks in Video Decoders, Page Tables, GPU Instruction Caches, and GF(2) Checksums.

**Six working hardware-level AI experiments that hijack silicon and parsers never meant for machine learning - plus one honest `NO-GO` experiment we killed when the numbers did not hold up.**  
Compile a 32-layer CNN into a standard `.h264` video file (`0` residuals, `SM = 0%`). Fine-tune `Qwen3-8B` inside `18-23 KiB` Linux MMU page-table swaps (`0` weight bytes modified). Bake an entire classifier into `6,493` NVIDIA `LOP3.LUT` opcodes inside L1 I-cache (`0` bytes weight VRAM). Resurrect erased source code across `4.29B` combinations in `2.04 ms` via GF(2) CRC32 algebra. Drive a talking head at `7.4 kbps` with zero client AI. Compile a trained sentiment RNN directly into a `1.27 MiB` `.otf` font (`85.83%` SST-2, zero JS, HarfBuzz = CoreText).

[![Sister Repo: llm.asm](https://img.shields.io/badge/sister%20repo-alesha--pro%2Fllm.asm-38bdf8?style=flat-square)](https://github.com/alesha-pro/llm.asm)
[![X / Twitter](https://img.shields.io/badge/X-@superalesha-000000?style=flat-square&logo=x&logoColor=white)](https://x.com/superalesha)
[![Experiments](https://img.shields.io/badge/experiments-6%20PASS%20%7C%201%20KILLED-4ade80?style=flat-square)](#the-six-experiments)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-ef4444?style=flat-square)](LICENSE)

[The 6 Experiments](#the-six-experiments) · [1-Command Quick Verify](#1-command-quick-verify-mac--linux-no-gpu-required) · [Architecture Map](#silicon-map) · [Killed Experiments (TEX-KAN)](#killed-experiments-tex-kan-no-go) · [Sister Repo: llm.asm](https://github.com/alesha-pro/llm.asm)

</div>

---

## The Six Experiments

Every folder below contains the full reproducible source code, audit scripts, and lightweight demo artifacts so you can verify bit-exactness, zero residuals, and checksum recovery locally without retraining.

| # | Project | Hijacked Silicon / Primitive | Headline Verified Result | Instant Local Check |
|---|---|---|---|---|
| **01** | [**`01-silicon-bframe`**](01-silicon-bframe/) | Fixed-function H.264 video decoder ASIC (`weighted_bipred` + `Clip1_Y`) | 32-layer RGB denoising CNN compiled into `static_nn.h264` (`260.7 KB`, **`0` residual coeffs**). **`51.23 FPS`** on RTX 3090 NVDEC (`SM = 0%`, `DEC = 100%`), **`76.38 FPS`** on Apple M5 Pro VideoToolbox, **`+13.17 dB`** PSNR on Kodak24 (`25.04 dB`), **`0 / 25,952,256`** pixel diffs across 7 decoders. | `python3 01-silicon-bframe/run_demo.py --verify-bit-exact` |
| **02** | [**`02-pte-tuning`**](02-pte-tuning/) | Linux x86-64 MMU `4-KiB` page tables (`mmap MAP_FIXED\|MAP_SHARED`) | Fine-tunes `Qwen3-8B` BF16 with **`0` weight bytes modified** (identical SHA-256). Adapters are **`18.0-22.8 KiB`** (**`89.7x-113.6x`** smaller than LoRA rank-8), recovering **`99.27%-99.66%`** of LoRA NLL gain (`100%` valid JSON SQL, `95.8%` Math exact), **`1.90 ms`** single-layer / **`38.24 ms`** 8-layer live hot-switch. | `gcc -O3 -mavx2 -mfma -fopenmp 02-pte-tuning/pte_mmu_demo.c -o /tmp/pte_demo -lm` |
| **03** | [**`03-lop3-net`**](03-lop3-net/) | NVIDIA SM86 `LOP3.LUT` opcodes + `128 KiB` L1 Instruction Cache | Compiles 3-input differentiable logic nets directly into **`6,493` `LOP3.LUT`** SASS instructions (`114.2 KiB <= 128 KiB`). **`0 B`** weight VRAM, **`0`** weight `LDG`, **`0`** spills, **`0.0%`** `dmon` DRAM BW. **`7.76B-8.73B samples/s`** peak (**`25.7x-119.8x`** vs C++ cuBLAS FP16), retaining **`98.8%-100.3%`** concurrent 256 MB LLM decode BW. | Inspect [`03-lop3-net/sass/`](03-lop3-net/sass/) (`cuobjdump -sass`) |
| **04** | [**`04-lazarus-crc`**](04-lazarus-crc/) | GF(2) linear algebra over CRC32 + `Qwen2.5-Coder-1.5B` FIM beam search | Resurrects 4 zeroed code holes (`41-72` erased bytes) across `256^4 = 4.29B` joint neural candidates in **`2.04 ms`** native C++17 MITM search. **`12/14`** exact recovery on primary expressions (`3/14` dictionary) and **`9/14`** on random spans (`0/14` dictionary), **`cmp = 0`**, installable `.whl` proof included. | `python3 04-lazarus-crc/proof/replay.py` |
| **05** | [**`05-codec-puppet`**](05-codec-puppet/) | Stock H.264 Baseline L3.0 decoder (CPU `h264` / NVDEC `h264_cuvid`) | Audio-driven talking head rendered purely via synthetic motion vectors over 2 `I_PCM` reference frames with **`0` client neural net**, **`0` video encoder**, and **`0` DCT residual bytes** (`450/450` P-frames `CBP = 0`). **`7.395 kbps`** P-frame bitrate (`32 B` median/frame), **`0`** diff CPU vs NVDEC across `44.4 MB`, mouth `r = 0.801`. | `python3 05-codec-puppet/verify_h264_puppet.py 05-codec-puppet/demo/puppet_demo.h264 --cpu-only` |
| **06** | [**`06-shaper-net`**](06-shaper-net/) | OpenType `GSUB` text shaper (HarfBuzz / Apple CoreText) | 2-head discrete-state recurrent sentiment net compiled into `ShaperNet.otf` (`1.27 MiB`, `878` glyphs, `779` lookups, **`0` JS / WASM / SVG**). **`85.83%`** on `1,821` unseen SST-2 reviews (`47.61%` same-shape random control, `59.58%` keyword FSM), **`1,821/1,821`** exact glyph parity on HarfBuzz and CoreText, `8,332 inputs/s`. | `echo "a gorgeous, witty movie. =>" \| hb-shape 06-shaper-net/dist/ShaperNet.otf --no-positions --no-clusters` |

---

## 1-Command Quick Verify (Mac / Linux, No GPU Required)

Clone the repo (~2 MB) and verify three projects immediately using only Python 3 standard library and `ffmpeg`:

```bash
git clone https://github.com/alesha-pro/weird-silicon.git
cd weird-silicon

# 1. Run a 32-layer denoising CNN inside your H.264 video decoder (Apple VideoToolbox or CPU FFmpeg)
python3 01-silicon-bframe/run_demo.py --verify-bit-exact

# 2. Replay the 4.29B-candidate GF(2) CRC32 + SHA-256 Python wheel resurrection (cmp = 0, stdlib only)
python3 04-lazarus-crc/proof/replay.py

# 3. Audit all 450 zero-residual P-frames of the 7.4 kbps H.264 talking head
python3 05-codec-puppet/verify_h264_puppet.py 05-codec-puppet/demo/puppet_demo.h264 --cpu-only

# 4. Run a sentiment neural net inside your OpenType text shaper (zero JS, outputs badge.POS / badge.NEG)
echo "a gorgeous, witty, seductive movie. =>" | hb-shape 06-shaper-net/dist/ShaperNet.otf --no-positions --no-clusters
```

On Linux x86-64 with AVX2, also verify live `4-KiB` MMU page-table adapter switching in 2 seconds without downloading `Qwen3-8B`:

```bash
gcc -O3 -mavx2 -mfma -fopenmp 02-pte-tuning/pte_mmu_demo.c -o /tmp/pte_mmu_demo -lm
OMP_NUM_THREADS=8 /tmp/pte_mmu_demo --synthetic \
  02-pte-tuning/adapters/adapter_sql_json.pte \
  02-pte-tuning/adapters/adapter_style_math.pte 0
```

---

## Silicon Map

```mermaid
flowchart TB
    WS["weird-silicon"]
    WS --> P1["01-silicon-bframe<br/>H.264 Video ASIC (NVDEC / VideoToolbox)<br/>weighted_bipred + Clip1_Y -> 32-layer CNN"]
    WS --> P2["02-pte-tuning<br/>CPU MMU 4-KiB Page Tables<br/>mmap MAP_FIXED -> 0-byte weight-diff LLM adapters"]
    WS --> P3["03-lop3-net<br/>GPU SM86 L1 I-Cache + LOP3.LUT<br/>weights baked in imm8 -> 0 B VRAM, 0% DRAM BW"]
    WS --> P4["04-lazarus-crc<br/>GF(2) CRC32 Affine Algebra + FIM<br/>256^4 joint join in 2.04 ms -> bit-exact code repair"]
    WS --> P5["05-codec-puppet<br/>H.264 Motion Compensation Engine<br/>GRU -> raw MVs -> 7.4 kbps zero-client-AI avatar"]
    WS --> P6["06-shaper-net<br/>OpenType GSUB Text Shaper (HarfBuzz / CoreText)<br/>1.27 MiB .otf -> 85.83% SST-2, 0 JS / WASM"]
```

---

## Killed Experiments: `TEX-KAN` (`NO-GO`)

Not every weird-silicon idea beats boring math. In the same round of experiments, we built **`TEX-KAN`**: a 2-layer Kolmogorov-Arnold Network storing 128 learned non-separable 3D activation cubes (`8x8x8` SNORM16 + box-pooled mipmaps) in GPU texture memory and evaluating them through NVIDIA RTX 3090 fixed-function texture mapping units (`tex3DLod` -> confirmed `TEX.SCR.LL` in SM86 SASS).

- **What worked:** Calibrated fixed-point trilinear/mip simulator matched live RTX 3090 hardware `tex3DLod` to **`5.96e-8`** max absolute error across 1M uniform coordinates x 18 LODs (`2.98e-7` on the trained 2-layer network).
- **Why we killed it:** On 1,000,000 3D points per batch (RTX 3090, CUDA events, 31 randomized rounds), hardware texture evaluation was **slower** than fused CUDA math baselines and had worse test MSE:

| Model (1M 3D Points / Batch, RTX 3090) | Median Latency | Throughput | Test MSE | PSNR | Verdict |
|---|---:|---:|---:|---:|---|
| **TEX-KAN (`tex3DLod`, LOD 0)** | `1.046 ms` | `956.1 batches/s` | `7.12e-4` | `37.50 dB` | **`0.332x-0.629x` slower (NO-GO)** |
| Fused CUDA Cubic B-Spline KAN | `0.658 ms` | `1,519.2 batches/s` | `8.69e-6` | `56.63 dB` | `1.59x` faster, `+19.1 dB` |
| Fused CUDA Precomputed Cubic Polynomial | `0.347 ms` | `2,882.8 batches/s` | `8.69e-6` | `56.63 dB` | `3.02x` faster, `+19.1 dB` |
| Fused CUDA 1D Software LUT-KAN | `0.199 ms` | `5,027.5 batches/s` | `8.29e-5` | `46.83 dB` | `5.26x` faster, `+9.3 dB` |
| Eager PyTorch FP16 MLP | `3.448 ms` | `290.0 batches/s` | `7.24e-4` | `37.42 dB` | Unfused baseline only |

Additional disqualifiers: hardware mipmap LOD smoothing (`LOD 0.5`) reduced noisy-input MSE by `20.66%` but added `+0.343 ms` latency (non-monotonic across LODs), and uploading `149.8 KB` of SNORM16 cubes consumed `2.0 MiB` (`2,097,152 B`) of device memory due to GPU allocation granularity. Our stop rule required `>= 5x` speedup over fused CUDA baselines; we measured `0.33x-0.63x` and killed the project immediately.

---

## Sister Project & Author

- **Sister repository:** [**`alesha-pro/llm.asm`**](https://github.com/alesha-pro/llm.asm) - a self-evolving bare-metal UEFI Ring-0 AI OS and hand-assembled SM86 SASS inference engine running `Qwen4-35B-A3B` with zero Linux, zero CUDA, and zero `libc`.
- **Follow builds & hardware teardowns on X:** [**`@superalesha`**](https://x.com/superalesha)
- **License:** [MITNC-1.0](LICENSE) (MIT + NO CLAUDE License); the initial release was published under MIT, see [NOTICE](NOTICE). Note on [`05-codec-puppet`](05-codec-puppet/): evaluation used the GRID Audio-Visual Speech Corpus speaker `s1` (`CC-BY-4.0`, Zenodo `10.5281/zenodo.3625687`); no third-party dataset video or audio is redistributed in this repository.

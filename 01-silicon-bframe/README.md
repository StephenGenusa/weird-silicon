# 01-silicon-bframe

**A 32-layer RGB denoising CNN compiled directly into a standard ITU-T H.264 video file (`static_nn.h264`, 0 residual coefficients) that runs inside hardware video decoder ASICs.**

[![Repo](https://img.shields.io/badge/repo-weird--silicon-38bdf8?style=flat-square)](../README.md)
[![Bitstream](https://img.shields.io/badge/bitstream-260.7%20KB%20%7C%200%20residuals-4ade80?style=flat-square)](static_nn.h264)
[![Bit--Exact](https://img.shields.io/badge/bit--exact-0%20%2F%2025.95M%20px-a78bfa?style=flat-square)](#cross-silicon-bit-exactness)
[![License: MIT](https://img.shields.io/badge/license-MIT-f59e0b?style=flat-square)](../LICENSE)

---

## How It Works

Every B-frame in [`static_nn.h264`](static_nn.h264) disables deblocking (`disable_deblocking_filter_idc = 1`), sets `coded_block_pattern = 0` (**zero DCT residual coefficients**), and executes exact ITU-T H.264 §8.4.2.3.2 explicit weighted bi-prediction (`weighted_bipred_idc = 1`, `log2_weight_denom = 4`):

```text
F_t[c, y, x] = Clip1_Y( ((w0[c] * A[s0(c), y + dy0, x + dx0] + w1[c] * B[s1(c), y + dy1, x + dx1] + 16) >> 5) + o[c] )
```

- **Multi-channel spatial tiling:** 12 feature channels are packed into a `6x2` luma canvas (`1536x512` for `256x256` tiles with `16 px` edge padding -> `224x224` interior RGB; also compiled with identical weights to `128x128` tiles in [`static_nn_128tile.h264`](static_nn_128tile.h264), `68.6 KB`).
- **Weights & routing:** Per-channel signed INT8 weights `w0, w1 in [-48, +48]` and biases `o in [-128, +127]` live inside H.264 `pred_weight_table` entries aliased via `RPLM` (`ref_pic_list_modification`). Spatial kernel offsets and cross-channel routing are encoded purely as macroblock motion vectors.
- **Non-linearity:** `Clip1_Y` clamps every intermediate activation to `[0, 255]`, giving native ReLU / bilateral min-max shrinkage (`a - Clip1_Y(a - b) = min(a, b)`) across **8 residual stages x 4 B-frames = 32 B-frames** (`1,152` signed INT8 parameters, max 5 live DPB reference frames via `LTR 0` + `MMCO=1` eviction).
- **Live inference:** Prepend any RGB image as a single lossless `I_PCM` IDR frame (`[SPS + PPS | input_I_PCM | static_nn.h264]`) and pass it to any standard H.264 decoder (Apple VideoToolbox, NVIDIA NVDEC, or CPU FFmpeg). Frame 32 holds the denoised RGB image.

---

## 1-Command Check (Mac / Linux / NVIDIA)

Requires only Python 3 (standard library) and `ffmpeg` - no PyTorch, NumPy, or CUDA needed:

```bash
# Runs static_nn.h264 on sample_noisy.png using Apple VideoToolbox (macOS) or CPU FFmpeg (Linux),
# and asserts 0 differing pixels out of 25,952,256 between hardware and CPU decoders:
python3 run_demo.py --verify-bit-exact

# Run on your own image:
python3 run_demo.py --input your_noisy_photo.png --output denoised.png --verify-bit-exact

# Audit static_nn.h264 macroblock-by-macroblock (98,304 MBs, 0 residual coeffs):
python3 audit_zero_residual.py static_nn.h264
```

Native Apple Silicon hardware VideoToolbox verifier (`RequireHardwareAcceleratedVideoDecoder = true`):

```bash
swiftc -O mac_vt_verify.swift -o mac_vt_verify
python3 run_demo.py --keep-stream demo_full.h264
./mac_vt_verify demo_full.h264 /tmp/vt_out.raw --repeats 20
```

---

## Verified Benchmarks

### Held-Out Kodak24 Denoising (`224x224`, 20% Salt-and-Pepper + `sigma = 20` Gaussian)

Trained on 3,000 Imagenette2-320 photos via 2-stage FP32 warm-start + exact ITU-T H.264 integer QAT (`STE`):

| Method | PSNR (dB) | Gain vs Noisy | SSIM | Notes |
|---|---:|---:|---:|---|
| Raw Corrupted Input | `11.87` | - | `0.1210` | 20% S&P + `sigma=20` Gaussian |
| 1-Stage H.264 Ablation (4 B-frames) | `17.15` | `+5.28 dB` | `0.2392` | Depth is required |
| Converged Optimal Linear 5x5 Conv | `21.14` | `+9.27 dB` | `0.4021` | Trained on same Imagenette2-320 split |
| Best Tuned Gaussian (`sigma=2.0`) | `21.35` | `+9.48 dB` | `0.4922` | Blurs edges and spikes |
| Classical 3x3 Median Filter | `23.35` | `+11.48 dB` | `0.5228` | Leaves grain and double-spike speckles |
| **SILICON-BFRAME (`static_nn.h264`, 32 Bf)** | **`25.04`** | **`+13.17 dB`** | **`0.6212`** | **`+3.90 dB` vs Opt. Linear, `+1.69 dB` vs Median** |

### Hardware Throughput & Concurrent SM + NVDEC Execution

| Configuration | Silicon Block | Throughput | Latency | `nvidia-smi dmon` (`SM` / `DEC`) |
|---|---|---:|---:|---|
| RTX 3090 NVDEC (`256x256` tiles, `260.7 KB`) | NVDEC (`libnvcuvid.so`) | **`51.23 FPS`** (`1,690.8 Bf/s`) | `19.52 ms` | **`SM = 0%`** / **`DEC = 100%`** |
| RTX 3090 NVDEC (`128x128` tiles, `68.6 KB`) | NVDEC (`libnvcuvid.so`) | **`140.72 FPS`** (`4,643.9 Bf/s`) | `7.11 ms` | **`SM = 0%`** / **`DEC = 100%`** |
| Heavy FP16 GEMM Baseline (`4096x4096`) | RTX 3090 SM / TC | `96.79 TFLOPS` | - | `SM = 100%` / `DEC = 0%` |
| **Concurrent FP16 GEMM + NVDEC (`static_nn.h264`)** | **SM + NVDEC** | **`94.93 TFLOPS` (`-1.93%`) + `42.97 FPS`** | `23.27 ms` | **`SM = 100%`** / **`DEC = 97-100%`** |
| Apple M5 Pro Native VideoToolbox (`256x256` tiles) | M5 Pro Media Engine | **`76.38 FPS`** (`2,520.7 Bf/s`) | **`13.09 ms`** | `hw_accel = true`, 0% CPU/GPU ML |

### Cross-Silicon Bit-Exactness

Across all 33 frames (`1536x512` = **`25,952,256` pixels**), **0 differing pixels (`max_abs_diff = 0`)** across:
- PyTorch QAT (`SiliconResNet32`) vs pure-Python ITU-T H.264 reference simulator (`224x224x3` RGB interior)
- x86-64 CPU FFmpeg (`h264`)
- ARM64 CPU FFmpeg (default NEON)
- RTX 3090 NVDEC (`ffmpeg -threads 1 -hwaccel cuda`)
- RTX 3090 NVDEC Direct (`libnvcuvid.so` via [`nvdec_nn_runner.cpp`](nvdec_nn_runner.cpp))
- Apple M5 Pro Native VideoToolbox (`mac_vt_verify.swift`, `hw_accel = true`)
- macOS FFmpeg (`-hwaccel videotoolbox`)

---

## Honest Limits & Engineering Findings

- **8-bit DPB ceiling:** Every intermediate activation is quantized to unsigned `uint8` (`[0, 255]`) in the decoded picture buffer. You cannot represent FP16/BF16 activations or arbitrary wide linear combinations without chaining multiple B-frames.
- **FFmpeg ARM64 NEON 16-bit overflow constraint:** Using `log2_weight_denom = 6` with extreme weights (`w = 127, o = 127`) matched hardware NVDEC and Apple VideoToolbox bit-for-bit, but overflowed a signed 16-bit intermediate in default ARM64 NEON FFmpeg when `|w0*255| + |w1*255| + |o0+o1+1|*(1<<logWD) > 32767`. Constraining `SiliconResNet32` to `log2_weight_denom = 4` and `w0, w1 in [-48, +48]` keeps worst-case intermediates at `28,560 < 32,767`, making every software and hardware decoder agree with `0` differing pixels.
- **Concurrent GEMM delta (`-1.93%`):** Running NVDEC at 100% alongside 100% SM FP16 GEMM causes a small `-1.93%` TFLOPS drop due to shared 350 W TDP headroom and GDDR6X memory bandwidth.

## Files

- [`static_nn.h264`](static_nn.h264) / [`static_nn_128tile.h264`](static_nn_128tile.h264) - compiled zero-residual 32-B-frame neural network bitstreams (`260.7 KB` / `68.6 KB`)
- [`run_demo.py`](run_demo.py) + [`sample_noisy.png`](sample_noisy.png) - zero-dependency stdlib + `ffmpeg` live inference & bit-exact verification script
- [`audit_zero_residual.py`](audit_zero_residual.py) - standalone macroblock-level H.264 zero-residual bitstream auditor
- [`h264_codec.py`](h264_codec.py) - pure-Python ITU-T H.264 Annex B encoder and §8.4.2.3.2 bit-exact simulator
- [`silicon_resnet32.py`](silicon_resnet32.py) & [`train_resnet32.py`](train_resnet32.py) - 32-B-frame architecture, QAT trainer, and bitstream compiler
- [`nvdec_nn_runner.cpp`](nvdec_nn_runner.cpp) & [`mac_vt_verify.swift`](mac_vt_verify.swift) - native NVIDIA `libnvcuvid.so` and Apple VideoToolbox hardware runners
- [`compile_and_benchmark.py`](compile_and_benchmark.py), [`phase1_gate.py`](phase1_gate.py), [`phase1_verify_rplm_deep.py`](phase1_verify_rplm_deep.py), [`benchmark_summary.json`](benchmark_summary.json) - full verification and benchmark suite

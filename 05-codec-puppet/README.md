# 05-codec-puppet

**Audio-driven talking head at `7.4 kbps` with zero client neural network, zero video encoder, and zero DCT pixel residual bytes - rendered natively by any stock H.264 decoder.**

[![Repo](https://img.shields.io/badge/repo-weird--silicon-38bdf8?style=flat-square)](../README.md)
[![P--Frame Bitrate](https://img.shields.io/badge/P--frame%20bitrate-7.395%20kbps-4ade80?style=flat-square)](demo/puppet_demo.h264)
[![Residuals](https://img.shields.io/badge/DCT%20residuals-0%20%2F%20450%20P--frames-a78bfa?style=flat-square)](#instant-verification-mac--linux)
[![License: MIT](https://img.shields.io/badge/license-MIT-f59e0b?style=flat-square)](../LICENSE)

---

## How It Works

Instead of sending compressed video or running a neural renderer on the receiver, **CODEC-PUPPET** turns a stock ITU-T H.264 Baseline Level 3.0 video decoder into a motion-vector puppet engine:

1. **Startup (2 lossless `I_PCM` reference frames, `197.7 KB` once):** The stream sends a neutral portrait (`ref_idx = 0`) plus a compact mouth/jaw motion-atlas reference frame (`ref_idx = 1`).
2. **Sender (`224,142`-param GRU, `0.155 ms/frame` CPU):** Maps live 16 kHz audio mel features directly to macroblock motion vectors and reference-frame selectors (`ref_idx`), emitting raw H.264 Baseline P-slice NALs directly from [`core/avc.py`](core/avc.py) with **zero video encoder** and **`coded_block_pattern = 0` (`0` DCT residual coefficients)**.
3. **Receiver (any stock H.264 decoder - VLC, FFmpeg, browser, or hardware NVDEC):** Decodes pure motion compensation over the two cached reference frames. No client ML runtime, no shaders, no custom decoder.

---

## Instant Verification (Mac / Linux)

Inspect [`demo/puppet_demo.h264`](demo/puppet_demo.h264) (`214 KB`, 2 `I_PCM` reference frames + 450 zero-residual P-frames = 18.0 s @ 25 fps) with zero external Python packages (stdlib + `ffmpeg`):

```bash
# Audit every macroblock across all 450 P-frames (0 nonzero CBP, 0 intra MBs) + CPU h264 decode:
python3 verify_h264_puppet.py demo/puppet_demo.h264 --cpu-only

# On NVIDIA GPU with NVDEC (h264_cuvid), also assert 0-byte diff CPU vs NVDEC across 44.4 MB:
python3 verify_h264_puppet.py demo/puppet_demo.h264 --gpu 0

# Or open demo/puppet_demo.h264 directly in VLC / ffplay:
ffplay -framerate 25 demo/puppet_demo.h264
```

---

## Verified Metrics

### Bitstream & Cross-Decoder Audit ([`verify_report.json`](verify_report.json))

| Metric | Verified Result |
|---|---:|
| **Profile / Geometry** | H.264 Baseline (`profile_idc = 66`), Level 3.0, `256x256 @ 25 fps`, 2 ref frames |
| **Total Bitstream Size (`18.00 s`)** | `214,321 B` (`197,682 B` startup SPS/PPS + 2 `I_PCM` refs; `16,639 B` across 450 P-frames) |
| **P-Frame Bitrate (`25 fps`)** | **`7.395 kbps`** (`36.98 B` mean, **`32.0 B` median**, `29-75 B` range) |
| **Total Bitrate (incl. startup over `18 s`)** | `95.254 kbps` |
| **Zero-Residual Syntax Audit** | **`450 / 450`** P-frames `CBP = 0` (`0` nonzero residual MBs across `8,100` explicit inter MBs + `107,100` `P_Skip` MBs; `0` intra MBs in P-slices; `0.0%` residual bytes) |
| **CPU `h264` vs RTX 3090 NVDEC `h264_cuvid`** | **`44,433,408 B`** (`452` frames), **`max_abs_diff = 0`**, **`PSNR = inf`**, `exact_bitwise_match = true` |
| **Sender Model Latency** | `224,142`-param GRU: **`0.155 ms/frame`** CPU (`0.196 ms/frame` incl. NAL emission), `0.263 ms/frame` CUDA |

### Held-Out Speech Lip-Sync Quality (6 Held-Out Utterances, Mouth ROI `96x48` at `(80, 144)`)

| Method | Mouth Y PSNR | Mouth Y SSIM | Mouth PCA Corr | Lip-Opening Corr (`r`) | Lip Velocity MAE |
|---|---:|---:|---:|---:|---:|
| Neutral Static Portrait | `26.577 dB` | `0.7120` | - | - | - |
| 400 ms Shifted Audio Control | - | - | `0.282` | `0.101` | - |
| 5-NN Audio Lookup Baseline | `28.193 dB` | `0.8193` | `0.706` | `0.705` | `1.635 px/frame` |
| **CODEC-PUPPET GRU (Zero-Residual H.264)** | **`28.488 dB`** | **`0.8315`** | **`0.804`** | **`0.801`** | **`1.169 px/frame` (`-28.5%`)** |

Full-frame held-out Y PSNR / SSIM: `23.143 dB` / `0.7234`.

---

## Dataset Attribution & Honest Limits

- **Dataset Attribution (`CC-BY-4.0`):** Training and held-out evaluation used **The GRID Audio-Visual Speech Corpus** (Cooke et al., 2006), speaker `s1` (Zenodo DOI [`10.5281/zenodo.3625687`](https://zenodo.org/records/3625687), Creative Commons Attribution 4.0 International). **No third-party GRID dataset videos or audio files are redistributed in this repository**; only our MIT-licensed code, [`build_dataset.py`](build_dataset.py), and the synthetic zero-residual bitstream [`demo/puppet_demo.h264`](demo/puppet_demo.h264) are included.
- **Single-speaker & head-stabilized regime:** The current model is trained per speaker on a head-stabilized `256x256` crop with a fixed portrait and mouth-atlas reference pair. It demonstrates real-time lip synchronization purely via macroblock motion vectors, not full 3D head pose, arbitrary unseen identities, or lighting relighting.

## Files

- [`demo/puppet_demo.h264`](demo/puppet_demo.h264) - ready-to-play 214 KB zero-residual H.264 Baseline talking-head stream (450 P-frames)
- [`verify_h264_puppet.py`](verify_h264_puppet.py) - independent macroblock-level CAVLC zero-residual auditor + CPU/NVDEC bit-exactness verifier
- [`core/`](core/) - pure-Python H.264 Baseline writer (`avc.py`), GRU audio-to-MV model (`model.py`), training/eval pipeline (`run.py`, `render.py`, `replay.py`, unit tests)
- [`build_dataset.py`](build_dataset.py) - GRID `s1` head-stabilized dataset builder
- [`metrics.json`](metrics.json) & [`verify_report.json`](verify_report.json) - raw verified evaluation and audit reports

# 04-lazarus-crc

**Bit-exact resurrection of damaged source code and installable Python wheels across `256^4 = 4.29B` joint neural candidates in `2.04 ms` via GF(2) CRC32 meet-in-the-middle algebra.**

[![Repo](https://img.shields.io/badge/repo-weird--silicon-38bdf8?style=flat-square)](../README.md)
[![Native MITM](https://img.shields.io/badge/GF(2)%20join-2.04%20ms%20%7C%204.29B%20space-4ade80?style=flat-square)](#measured-performance)
[![Wheel Proof](https://img.shields.io/badge/wheel%20replay-cmp%20%3D%200%20%7C%20stdlib%20only-a78bfa?style=flat-square)](#instant-replay-mac--linux-no-gpu)
[![License: MIT](https://img.shields.io/badge/license-MIT-f59e0b?style=flat-square)](../LICENSE)

---

## How It Works

Given a corrupted source file or `ZIP_STORED` `.whl` archive with 4 zeroed regions (`41-72` erased bytes) and surviving metadata (`CRC32` + `SHA-256`, e.g. from a ZIP central directory and `.dist-info/RECORD`):

1. **Length-constrained FIM beam search:** `Qwen2.5-Coder-1.5B` (BF16) generates 256 exact-length printable single-line ASCII candidates independently for each of the 4 holes (`256^4 = 4,294,967,296` joint combinations).
2. **GF(2) affine CRC32 cancellation:** At fixed length, XORing a candidate's local CRC32 with that of zero bytes cancels the affine offset. A C++17 solver ([`join.cpp`](join.cpp)) shifts each hole's delta across the remaining suffix using 32 precomputed GF(2) basis vectors per hole.
3. **2-way Meet-in-the-Middle (MITM) join:** Builds `65,536` left-pair XOR deltas `(hole 0 ^ hole 1)` in a chained hash table and probes `65,536` right-pair deltas against `target_crc ^ damaged_crc ^ right_delta` - never enumerating 4.29 billion files.
4. **Cryptographic verification:** Every CRC32 hit receives a full-file CRC32 and `SHA-256` check against the surviving integrity digest.

---

## Instant Replay (Mac / Linux, No GPU)

Verify the real `pulsekit-0.1.0-py3-none-any.whl` resurrection (`64` erased bytes across 4 holes at offsets `80, 139, 197, 256`; `2^512` unconstrained space; `4.29B` joint neural space) using only Python 3 standard library:

```bash
python3 proof/replay.py
```

Expected output (`cmp = 0`, 0 differing bytes vs [`proof/original.whl`](proof/original.whl)):

```text
Ranks [1, 2, 5, 1] CRC32 8908c7a8 SHA256 True
Ranks [155, 160, 127, 124] CRC32 8908c7a8 SHA256 False
Whole wheel SHA256 841328429e5bf99b1ae662bdc971b30c6f453e8788d10a34816cfc527929441a diff 0 bytes
```

To compile and unit-test the native C++17 GF(2) MITM solver locally:

```bash
# Linux (with libssl-dev and zlib1g-dev):
g++ -O3 -std=c++17 -shared -fPIC join.cpp -lcrypto -lz -o join.so
python3 test_join.py

# macOS (with Homebrew openssl@3):
g++ -O3 -std=c++17 -shared -fPIC -I"$(brew --prefix openssl@3)/include" -L"$(brew --prefix openssl@3)/lib" join.cpp -lcrypto -lz -o join.so
python3 test_join.py
```

---

## Verified Benchmark Results

Evaluated on 14 freshly authored modules (10 Python including the `pulsekit` wheel, 4 C) across two independent mask regimes (`Qwen2.5-Coder-1.5B` base, RTX 3090):

| Four Holes Per File | FIM + GF(2) Join | Dictionary + Join | FIM Top-1 Only | Correct Hole in FIM Pool | Bytes Erased |
|---|---:|---:|---:|---:|---:|
| **Primary expressions (`9-22 B` each)** | **`12 / 14`** | `3 / 14` | `5 / 14` | `51 / 56` | `787 B` (`41-71 B`/file) |
| **Random spans (`12-20 B` each, same files)** | **`9 / 14`** | `0 / 14` | `2 / 14` | `50 / 56` | `841 B` (`51-72 B`/file) |

All 21 recovered outputs across both regimes passed `cmp` (0 differing bytes) and `sha256sum` against the originals. Removing the 256-entry cap on the dictionary baseline still only covered `7/14` primary and `0/14` random files, with FIM solving 5 primary files outside even the uncapped dictionary.

### Measured Performance

| Median Per File (RTX 3090 + C++17 Host Solver) | Primary | Random |
|---|---:|---:|
| FIM beam search (`4` holes x `256` width) | `1.452 s` | `1.311 s` |
| Native C++17 MITM table build (`65,536` pairs) | `0.221 ms` | `0.225 ms` |
| Probe + CRC recheck + SHA-256 verify | `0.754 ms` | `0.759 ms` |
| **Total native C++17 search (incl. delta prep)** | **`2.037 ms`** | **`2.252 ms`** |
| End-to-end loaded recovery (excl. baseline) | `1.455 s` | `1.313 s` |

On synthetic `64 KiB` stress tests (`stress.py`), the GF(2) basis method passed 12/12 injected positives and 12/12 missing-candidate negatives in `6.32-8.78 ms` (median `6.64 ms`, `256^4` virtual combinations each), plus 80 exhaustive unequal-pool tests and duplicate-key CRC32 collision (`01c9e042`) tests.

---

## Honest Scope & Limits

- **Known coordinates & intact checksums:** The solver assumes the 4 damaged byte offsets and exact lengths (`1-24 B` each) are known and that original `CRC32` + `SHA-256` metadata survive intact.
- **Tested regime only:** Evaluated on small single-file modules (`<= 384`-token prefix/suffix context), printable single-line ASCII, and uncompressed `ZIP_STORED` wheel members. It does **not** recover arbitrary compressed `DEFLATE` bitstreams, erased metadata, unknown-length holes, or arbitrary binary blobs.
- **Unpredictable literals fail cleanly:** Custom tariffs (`routefee.py`) and arbitrary constants (`mosaic.py`) can fall outside the 256-candidate beam; when no candidate tuple matches both CRC32 and SHA-256, no corrupted output is emitted.
- **Integrity vs authenticity:** `SHA-256` verifies integrity against surviving archive metadata; it does not authenticate untrusted archives.

## Files

- [`proof/`](proof/) - self-contained wheel proof (`damaged.whl`, `original.whl`, `recovered.whl`, `pools.json`, `replay.py`)
- [`join.cpp`](join.cpp) - C++17 GF(2) CRC32 shift-basis + chained MITM hash-join solver
- [`core.py`](core.py), [`engine.py`](engine.py), [`lazarus-crc`](lazarus-crc) - Python wrapper, `Qwen2.5-Coder-1.5B` exact-length beam search, dictionary baseline, and CLI
- [`fixtures.py`](fixtures.py), [`test_join.py`](test_join.py), [`stress.py`](stress.py), [`verify.py`](verify.py), [`benchmark.json`](benchmark.json) - test suite, stress harness, and full benchmark records

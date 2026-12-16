# 02-pte-tuning

**Fine-tuning `Qwen3-8B` BF16 without modifying a single byte of physical model weights - the entire adapter lives inside Linux `4-KiB` virtual memory page-table permutations (`18.0-22.8 KiB`).**

[![Repo](https://img.shields.io/badge/repo-weird--silicon-38bdf8?style=flat-square)](../README.md)
[![Adapter Size](https://img.shields.io/badge/adapter-18.0--22.8%20KiB-4ade80?style=flat-square)](adapters/)
[![Weight Diff](https://img.shields.io/badge/weight%20bytes%20changed-0%20B%20(SHA--256%20identical)-a78bfa?style=flat-square)](#native-linux-mmu-proof)
[![License: MIT](https://img.shields.io/badge/license-MIT-f59e0b?style=flat-square)](../LICENSE)

---

## How It Works

In `Qwen3-8B` BF16, each MLP `gate_proj` matrix has shape `12,288 x 4,096` (`96.0 MiB` = `24,576` exact Linux `4-KiB` pages, `2.0` pages per BF16 row). Instead of adding low-rank matrices `A * B` (LoRA) or mutating weights, **PTE-TUNING** freezes the physical weight file read-only (`0444`) and learns a sparse list of `4-KiB` page-pair swaps across 8 upper-mid `gate_proj` layers (`12, 15, 18, 21, 24, 27, 30, 33`).

At inference time on Linux, the OS MMU applies the adapter via `mmap(..., PROT_READ, MAP_FIXED | MAP_SHARED, fd, src_offset)`:
- **Zero weight copies:** multiple adapters (`Base`, `Adapter A`, `Adapter B`) share the exact same physical RAM pages across concurrent OS processes (`Shared_Clean`, zero `Private_Dirty` weight pages).
- **Zero extra FLOPs:** unlike LoRA, inference runs the unmodified `gate_proj` GEMV with zero `A * B` side-branch compute.
- **Instant hot-switching:** switching tasks rewrites page table entries in milliseconds while the underlying backing file SHA-256 never changes.

---

## Instant 2-Second Linux MMU Demo (No `Qwen3-8B` Required)

Compile and run [`pte_mmu_demo.c`](pte_mmu_demo.c) on any Linux x86-64 machine with AVX2 using the real trained `.pte` adapters in [`adapters/`](adapters/):

```bash
gcc -O3 -mavx2 -mfma -fopenmp pte_mmu_demo.c -o pte_mmu_demo -lm

# Self-contained run with a generated 96 MiB BF16 backing file (auto-cleaned on exit):
OMP_NUM_THREADS=8 ./pte_mmu_demo --synthetic \
  adapters/adapter_sql_json.pte \
  adapters/adapter_style_math.pte 0
```

This creates 3 simultaneous read-only `MAP_SHARED` virtual mappings over one physical backing file, remaps `4-KiB` PTEs for Adapter A and Adapter B, asserts **0 bitwise mismatches** against explicit `memcpy` AVX2+FMA BF16 GEMV, verifies **identical SHA-256** before and after, benchmarks in-place hot-switching, and forks 2 child processes to report shared physical memory via `/proc/<pid>/smaps_rollup`.

---

## Verified `Qwen3-8B` BF16 Results

Evaluated on 8 `gate_proj` layers (`12, 15, 18, 21, 24, 27, 30, 33`) across held-out SQL-in-JSON schemas and structured Style-Math derivations, plus held-out English general perplexity:

| Method | Adapter Size | SQL NLL | SQL Valid JSON | SQL Exact | Math NLL | Math Exact | Gen PPL Delta | Weight Bytes Modified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen3-8B` | `0 KiB` | `1.717` | `0.0%` | `0.0%` | `1.235` | `0.0%` | `0.00%` | `0 B` |
| Random PTE Swaps | `32.00 KiB` | `1.708` | `0.0%` | `0.0%` | `1.220` | `0.0%` | `+1.90%` | `0 B` |
| LoRA (`rank=8`) | `2,048.00 KiB` | `0.0183` | `100.0%` | `91.7%` | `0.00004` | `100.0%` | `+0.52% / -0.25%` | `0 B` (`+A*B` compute) |
| **PTE-TUNING (Ours)** | **`22.84 KiB` / `18.02 KiB`** | **`0.0308`** | **`100.0%`** | **`83.3%`** | **`0.00427`** | **`95.8%`** | **`+0.72% / +0.60%`** | **`0 B` (SHA-256 identical)** |

- **Compression vs LoRA rank-8:** **`89.68x`** smaller on SQL/JSON (`23,384 B`, `2,919` swap pairs, `5,838` live MMU page remaps) and **`113.63x`** smaller on Style-Math (`18,456 B`, `2,303` swap pairs, `4,606` live MMU page remaps).
- **LoRA NLL gain recovered:** **`99.27%`** (SQL/JSON) and **`99.66%`** (Style-Math).

---

## Native Linux MMU Proof (AMD EPYC 7642)

### 8-Layer Live `Qwen3-8B` Generation ([`live_mmu_generate.py`](live_mmu_generate.py))
- Backing file (`805,306,368 B`, 8 layers read-only): SHA-256 `b39561f7971b83172d4a57bb404b26f3c2bbba55da6c87ab069fac847fb6816e` before and after (`sha256_unchanged = true`).
- Live attach Adapter A (`5,838` remaps): **`54.963 ms`**.
- Live in-place hot-switch A -> B (`4,606` remaps): **`38.244 ms`**.
- Restore Base: **`23.522 ms`**, `max_abs_diff_base_vs_restored = 0.0` (bit-exact); Adapter A vs Base logit max diff `19.625`, Adapter B vs Base `7.52344`.

### Native C MMU + AVX2 GEMV Proof ([`pte_mmu_demo.c`](pte_mmu_demo.c), Layer 12, `96.0 MiB`, `24,576` Pages)
- SHA-256 before and after: `d39ccadb07836d63a0b55040f37d194fad8b41aba4a07bf467fcd1e6341b8c35` (`UNCHANGED: PASS`).
- Single-layer hot-switch (`Adapter A -> Base -> Adapter B`): **`1.895 ms`** (32 threads).
- Bitwise verification vs explicit `memcpy`: **`0` mismatches** on both adapters.
- Median AVX2+FMA GEMV latency (32 threads): Base `0.6281 ms`, MMU Adapter A `0.6306 ms` (`+0.40%`), MMU Adapter B `0.6267 ms` (`-0.22%`).
- 3 Simultaneous OS Processes (`/proc/<pid>/smaps_rollup`): Parent RSS `297.0 MB` / PSS `59.4 MB`; Child A & Child B each RSS `98.7 MB` / PSS `19.7 MB` (`Shared_Clean 98.5 MB`, `Private_Dirty 24 KB`).

---

## Honest Limits (CPU `4 KiB` vs CUDA VMM `2 MiB`)

- **GPU CUDA VMM granularity:** Probed directly on RTX 3090 via [`cuda_vmm_probe.cu`](cuda_vmm_probe.cu): `cuMemGetAllocationGranularity` returns **`2,097,152 B` (`2.0 MiB`)** = 256 BF16 rows per granule. CPU Linux MMU runs at **`4,096 B` (`4 KiB`)** = `0.5` BF16 rows per page (**`512x` finer**). Fine-grained page-table tuning therefore requires CPU/RAM MMU (or future fine-grained GPU page tables) and is not a drop-in CUDA VMM primitive on current NVIDIA GPUs.
- **VMA count & kernel limits:** Remapping thousands of individual `4-KiB` pages increases process VMA count (`/proc/self/maps`). Multi-adapter deployments should ensure `vm.max_map_count` is large enough for the active swap budget.
- **Expressivity ceiling:** Pure page permutation cannot invent weight magnitudes outside the pretrained distribution; it trails LoRA rank-8 slightly on exact match (`83.3%` vs `91.7%` SQL, `95.8%` vs `100%` Math) in exchange for `~100x` smaller adapters and zero extra weight memory or compute.

## Files

- [`adapters/`](adapters/) - trained `adapter_sql_json.pte` (`22.84 KiB`) and `adapter_style_math.pte` (`18.02 KiB`)
- [`pte_mmu_demo.c`](pte_mmu_demo.c) & [`libpte_mmu.c`](libpte_mmu.c) - native Linux `mmap(MAP_FIXED | MAP_SHARED)` C proof and shared library
- [`cuda_vmm_probe.cu`](cuda_vmm_probe.cu) - CUDA VMM allocation granularity probe (`2 MiB` vs `4 KiB`)
- [`pte_module.py`](pte_module.py), [`train_eval.py`](train_eval.py), [`live_mmu_generate.py`](live_mmu_generate.py) - full PyTorch training, evaluation, and live zero-copy `Qwen3-8B` MMU runner
- [`extract_backing.py`](extract_backing.py), [`inspect_geometry.py`](inspect_geometry.py), [`build_datasets.py`](build_datasets.py), [`data/`](data/) - dataset and weight-backing utilities
- [`metrics.json`](metrics.json), [`mmu_demo_results.json`](mmu_demo_results.json), [`live_mmu_generation.json`](live_mmu_generation.json), [`geometry.json`](geometry.json) - raw verified benchmark outputs

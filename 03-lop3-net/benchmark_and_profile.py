"""
LOP3-NET Phase 2 Rigorous Benchmarking, Hardware Profiling & Co-Execution Contention Duel.
Runs strictly on CUDA_VISIBLE_DEVICES=3 (visible as cuda:0).
MIT License.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from lop3_net import CompiledLOP3Kernel
from train import BaselineMLP


import sys
LIB_CPP_PATH = str(Path(__file__).resolve().parent / "libbenchmark_cpp.so")
NCU_BIN = "ncu"


class CppBenchLib:
    def __init__(self, path: str = LIB_CPP_PATH):
        self.lib = ctypes.CDLL(path)

        self.bench_pack = self.lib.bench_pack_u8_to_swar_ms
        self.bench_pack.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.bench_pack.restype = ctypes.c_float

        self.mlp_create = self.lib.cublas_mlp_create
        self.mlp_create.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self.mlp_create.restype = ctypes.c_void_p

        self.mlp_destroy = self.lib.cublas_mlp_destroy
        self.mlp_destroy.argtypes = [ctypes.c_void_p]
        self.mlp_destroy.restype = None

        self.mlp_bench = self.lib.cublas_mlp_bench_ms
        self.mlp_bench.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.mlp_bench.restype = ctypes.c_float

        self.mlp_launch = self.lib.cublas_mlp_launch_stream
        self.mlp_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.mlp_launch.restype = None

        self.launch_llm = self.lib.launch_llm_decode_stream
        self.launch_llm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.launch_llm.restype = None


def load_compiled_lop3(run_dir: Path, kernel_prefix: str) -> Tuple[CompiledLOP3Kernel, dict]:
    summary = json.loads((run_dir / "lop3_summary.json").read_text())
    comp_dir = run_dir / "compiled"
    so_path = comp_dir / f"{kernel_prefix}.so"
    cubin_path = comp_dir / f"{kernel_prefix}.cubin"
    cu_path = comp_dir / f"{kernel_prefix}.cu"
    sass_txt = (comp_dir / f"{kernel_prefix}_sass.txt").read_text()
    kernel = CompiledLOP3Kernel(
        so_path=so_path,
        cubin_path=cubin_path,
        cu_path=cu_path,
        kernel_prefix=kernel_prefix,
        in_dim=int(summary["in_dim"]),
        num_classes=10,
        stats_fast=None,
        stats_u8=None,
        ptxas_log="",
        full_sass_fast=sass_txt,
    )
    return kernel, summary


def bench_torch_fn_ms(fn, warmup: int = 30, iters: int = 200) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters


class Int8TensorCoreMLP(nn.Module):
    """Equal-architecture INT8 Tensor Core MLP using torch._int_mm (SM86 IMMA)."""

    def __init__(self, fp_mlp: BaselineMLP):
        super().__init__()
        linears = [m for m in fp_mlp.net if isinstance(m, nn.Linear)]
        self.w1_t = nn.Parameter(
            torch.clamp((linears[0].weight.detach() * 127.0).round(), -127, 127).to(torch.int8).t().contiguous(),
            requires_grad=False,
        )
        self.b1 = nn.Parameter(linears[0].bias.detach().half(), requires_grad=False)
        self.w2_t = nn.Parameter(
            torch.clamp((linears[1].weight.detach() * 127.0).round(), -127, 127).to(torch.int8).t().contiguous(),
            requires_grad=False,
        )
        self.b2 = nn.Parameter(linears[1].bias.detach().half(), requires_grad=False)
        w3_pad = torch.zeros(16, linears[2].weight.shape[1])
        w3_pad[:10] = linears[2].weight.detach()
        self.w3_t = nn.Parameter(
            torch.clamp((w3_pad * 127.0).round(), -127, 127).to(torch.int8).t().contiguous(),
            requires_grad=False,
        )
        b3_pad = torch.zeros(16)
        b3_pad[:10] = linears[2].bias.detach()
        self.b3 = nn.Parameter(b3_pad.half(), requires_grad=False)

    @torch.no_grad()
    def forward(self, x_i8: torch.Tensor) -> torch.Tensor:
        a1 = torch.relu(torch._int_mm(x_i8, self.w1_t).half() * (1.0 / 16129.0) + self.b1)
        a1_i8 = torch.clamp(a1 * 32.0, -127, 127).to(torch.int8)
        a2 = torch.relu(torch._int_mm(a1_i8, self.w2_t).half() * (1.0 / 4064.0) + self.b2)
        a2_i8 = torch.clamp(a2 * 32.0, -127, 127).to(torch.int8)
        out = torch._int_mm(a2_i8, self.w3_t).half() * (1.0 / 4064.0) + self.b3
        return out[:, :10].argmax(dim=1)


def run_benchmark_suite(run_dir: Path, dataset_name: str, mlp_key: str = "mlp_small"):
    cpp = CppBenchLib()
    kernel, lop3_sum = load_compiled_lop3(run_dir, f"lop3_{dataset_name}")
    mlp_info = json.loads((run_dir / "mlp_baselines.json").read_text())

    in_dim = int(lop3_sum["in_dim"])
    thresholds = lop3_sum["thresholds"]
    n_thresh = len(thresholds)
    t_u8 = [int(t * 255) for t in thresholds] + [0, 0, 0]

    ckpt = torch.load(run_dir / f"{mlp_key}.pt", map_location="cuda", weights_only=True)
    hidden = tuple(ckpt["hidden"])
    mlp_fp16 = BaselineMLP(hidden).cuda()
    mlp_fp16.load_state_dict(ckpt["state_dict"])
    mlp_fp16.eval().half()

    mlp_compiled = torch.compile(mlp_fp16, mode="reduce-overhead")

    mlp_fp32_tmp = BaselineMLP(hidden)
    mlp_fp32_tmp.load_state_dict(ckpt["state_dict"])
    mlp_int8 = Int8TensorCoreMLP(mlp_fp32_tmp).cuda().eval()

    linears = [m for m in mlp_fp16.net if isinstance(m, nn.Linear)]
    w1, b1 = linears[0].weight.contiguous(), linears[0].bias.contiguous()
    w2, b2 = linears[1].weight.contiguous(), linears[1].bias.contiguous()
    w3, b3 = linears[2].weight.contiguous(), linears[2].bias.contiguous()
    h1, h2 = hidden
    cpp_mlp = cpp.mlp_create(
        h1, h2,
        w1.data_ptr(), b1.data_ptr(),
        w2.data_ptr(), b2.data_ptr(),
        w3.data_ptr(), b3.data_ptr(),
    )

    batches = [1024, 4096, 10016, 65536, 262144]
    rows = []
    print(f"\n==================== BENCHMARK: {dataset_name} (vs {mlp_key} {hidden}) ====================")
    print(f"LOP3-NET Test Acc : {lop3_sum['test_gpu_acc']*100:.2f}% | in_dim={in_dim} ({n_thresh} thresh) | Weight VRAM: 0 B")
    print(f"{mlp_key} FP16 Acc : {mlp_info[mlp_key]['acc_fp16']*100:.2f}% | Weight VRAM: {mlp_info[mlp_key]['fp16_weight_bytes']:,} B")

    for b in batches:
        w = (b + 31) // 32
        nw = (w + 31) // 32
        b_swar = w * 32

        dx_swar = torch.randint(0, 2**31 - 1, (nw, in_dim, 32), dtype=torch.int32, device="cuda")
        dp_bits = torch.zeros((4, w), dtype=torch.int32, device="cuda")
        dp_u8 = torch.zeros(b_swar, dtype=torch.uint8, device="cuda")
        d_img_u8 = torch.randint(0, 256, (b, 784), dtype=torch.uint8, device="cuda")

        dx_fp16 = torch.randn((b, 784), dtype=torch.float16, device="cuda")
        dx_i8 = torch.randint(-127, 127, (b, 784), dtype=torch.int8, device="cuda")
        da1 = torch.empty((b, h1), dtype=torch.float16, device="cuda")
        da2 = torch.empty((b, h2), dtype=torch.float16, device="cuda")
        dlog = torch.empty((b, 10), dtype=torch.float16, device="cuda")
        dpred_cpp = torch.empty(b, dtype=torch.uint8, device="cuda")

        ms_lop3_fast = kernel.bench_fast_ms(dx_swar.data_ptr(), dp_bits.data_ptr(), w, block_size=128, warmup=60, iters=500)
        ms_lop3_u8 = kernel.bench_u8_ms(dx_swar.data_ptr(), dp_u8.data_ptr(), w, b, block_size=128, warmup=60, iters=500)
        ms_pack = float(cpp.bench_pack(d_img_u8.data_ptr(), dx_swar.data_ptr(), b, n_thresh, t_u8[0], t_u8[1], t_u8[2], 30, 200))
        ms_lop3_e2e = ms_pack + ms_lop3_u8

        with torch.no_grad():
            ms_pt_eager = bench_torch_fn_ms(lambda: mlp_fp16(dx_fp16).argmax(1), warmup=30, iters=200)
            ms_pt_compile = bench_torch_fn_ms(lambda: mlp_compiled(dx_fp16).argmax(1), warmup=30, iters=200)
            ms_int8 = bench_torch_fn_ms(lambda: mlp_int8(dx_i8), warmup=30, iters=200)

        ms_cpp_fp16 = float(
            cpp.mlp_bench(
                cpp_mlp,
                dx_fp16.data_ptr(), da1.data_ptr(), da2.data_ptr(), dlog.data_ptr(), dpred_cpp.data_ptr(),
                b, 60, 500, 0
            )
        )

        sps_lop3_fast = b_swar / (ms_lop3_fast * 1e-3)
        sps_lop3_u8 = b / (ms_lop3_u8 * 1e-3)
        sps_lop3_e2e = b / (ms_lop3_e2e * 1e-3)
        sps_pt_eager = b / (ms_pt_eager * 1e-3)
        sps_pt_compile = b / (ms_pt_compile * 1e-3)
        sps_cpp_fp16 = b / (ms_cpp_fp16 * 1e-3)
        sps_int8 = b / (ms_int8 * 1e-3)

        row = {
            "batch": b,
            "lop3_fast_us": round(ms_lop3_fast * 1000.0, 2),
            "lop3_u8_us": round(ms_lop3_u8 * 1000.0, 2),
            "lop3_pack_us": round(ms_pack * 1000.0, 2),
            "lop3_e2e_us": round(ms_lop3_e2e * 1000.0, 2),
            "pt_fp16_eager_us": round(ms_pt_eager * 1000.0, 2),
            "pt_fp16_compile_us": round(ms_pt_compile * 1000.0, 2),
            "cpp_cublas_fp16_us": round(ms_cpp_fp16 * 1000.0, 2),
            "pt_int8_tc_us": round(ms_int8 * 1000.0, 2),
            "lop3_fast_Msps": round(sps_lop3_fast / 1e6, 2),
            "lop3_u8_Msps": round(sps_lop3_u8 / 1e6, 2),
            "lop3_e2e_Msps": round(sps_lop3_e2e / 1e6, 2),
            "pt_fp16_eager_Msps": round(sps_pt_eager / 1e6, 2),
            "pt_fp16_compile_Msps": round(sps_pt_compile / 1e6, 2),
            "cpp_cublas_fp16_Msps": round(sps_cpp_fp16 / 1e6, 2),
            "pt_int8_tc_Msps": round(sps_int8 / 1e6, 2),
            "speedup_vs_pt_eager": round(sps_lop3_fast / sps_pt_eager, 2),
            "speedup_vs_pt_compile": round(sps_lop3_fast / sps_pt_compile, 2),
            "speedup_vs_cpp_cublas_fp16": round(sps_lop3_fast / sps_cpp_fp16, 2),
            "speedup_vs_int8_tc": round(sps_lop3_fast / sps_int8, 2),
            "e2e_speedup_vs_cpp_cublas_fp16": round(sps_lop3_e2e / sps_cpp_fp16, 2),
        }
        rows.append(row)
        print(
            f"B={b:6d} | LOP3_fast={row['lop3_fast_us']:7.2f}us ({row['lop3_fast_Msps']:7.1f}M/s) "
            f"| LOP3_e2e={row['lop3_e2e_us']:7.2f}us ({row['lop3_e2e_Msps']:6.1f}M/s) "
            f"| cuBLAS_FP16={row['cpp_cublas_fp16_us']:7.2f}us ({row['cpp_cublas_fp16_Msps']:6.1f}M/s) "
            f"| PT_compile={row['pt_fp16_compile_us']:7.2f}us "
            f"| PT_eager={row['pt_fp16_eager_us']:7.2f}us "
            f"| Speedup(cuBLAS/compile/eager)={row['speedup_vs_cpp_cublas_fp16']:.1f}x / {row['speedup_vs_pt_compile']:.1f}x / {row['speedup_vs_pt_eager']:.1f}x"
        )

    # Cold-DRAM Ring-Buffer Benchmark (>256 MB distinct buffers -> 0% L2 hit!)
    print("\n--- COLD-DRAM RING-BUFFER STREAMING CHECK (Batch=65536, >256 MB distinct buffers) ---")
    b_cold = 65536
    w_cold = b_cold // 32
    nw_cold = w_cold // 32
    bytes_per_slot = nw_cold * in_dim * 32 * 4
    n_slots_lop3 = max(16, int(300e6 // bytes_per_slot) + 1)
    ring_lop3 = [torch.randint(0, 2**31 - 1, (nw_cold, in_dim, 32), dtype=torch.int32, device="cuda") for _ in range(n_slots_lop3)]
    dp_cold = torch.zeros((4, w_cold), dtype=torch.int32, device="cuda")

    n_slots_fp16 = 4
    ring_fp16 = [torch.randn((b_cold, 784), dtype=torch.float16, device="cuda") for _ in range(n_slots_fp16)]
    da1 = torch.empty((b_cold, h1), dtype=torch.float16, device="cuda")
    da2 = torch.empty((b_cold, h2), dtype=torch.float16, device="cuda")
    dlog = torch.empty((b_cold, 10), dtype=torch.float16, device="cuda")
    dpred = torch.empty(b_cold, dtype=torch.uint8, device="cuda")

    for i in range(n_slots_lop3):
        kernel.launch_fast_on_stream(ring_lop3[i].data_ptr(), dp_cold.data_ptr(), w_cold, 128, 1, 0)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    iters_cold = 64
    e0.record()
    for i in range(iters_cold):
        kernel.launch_fast_on_stream(ring_lop3[i % n_slots_lop3].data_ptr(), dp_cold.data_ptr(), w_cold, 128, 1, 0)
    e1.record()
    torch.cuda.synchronize()
    ms_cold_lop3 = e0.elapsed_time(e1) / iters_cold
    sps_cold_lop3 = b_cold / (ms_cold_lop3 * 1e-3)

    for i in range(n_slots_fp16):
        cpp.mlp_launch(cpp_mlp, ring_fp16[i].data_ptr(), da1.data_ptr(), da2.data_ptr(), dlog.data_ptr(), dpred.data_ptr(), b_cold, 1, 0)
    torch.cuda.synchronize()
    e0.record()
    for i in range(iters_cold):
        cpp.mlp_launch(cpp_mlp, ring_fp16[i % n_slots_fp16].data_ptr(), da1.data_ptr(), da2.data_ptr(), dlog.data_ptr(), dpred.data_ptr(), b_cold, 1, 0)
    e1.record()
    torch.cuda.synchronize()
    ms_cold_fp16 = e0.elapsed_time(e1) / iters_cold
    sps_cold_fp16 = b_cold / (ms_cold_fp16 * 1e-3)

    ldg_count = lop3_sum["sass_fast"]["ldg_count"]
    lop3_input_bytes_per_sample = (ldg_count * 128.0) / 1024.0
    fp16_input_bytes_per_sample = 784 * 2.0
    fp16_weight_bytes = mlp_info[mlp_key]["fp16_weight_bytes"]
    lop3_cold_dram_gbps = (b_cold * (lop3_input_bytes_per_sample + 0.5)) / (ms_cold_lop3 * 1e-3) / 1e9

    cold_result = {
        "batch": b_cold,
        "ring_mb_lop3": round(n_slots_lop3 * bytes_per_slot / 1e6, 1),
        "ring_mb_fp16": round(n_slots_fp16 * b_cold * 784 * 2 / 1e6, 1),
        "lop3_cold_us": round(ms_cold_lop3 * 1000.0, 2),
        "lop3_cold_Msps": round(sps_cold_lop3 / 1e6, 1),
        "cpp_fp16_cold_us": round(ms_cold_fp16 * 1000.0, 2),
        "cpp_fp16_cold_Msps": round(sps_cold_fp16 / 1e6, 1),
        "cold_speedup_vs_cpp_fp16": round(sps_cold_lop3 / sps_cold_fp16, 2),
        "lop3_weight_bytes_per_sample": 0.0,
        "lop3_input_bytes_per_sample": round(lop3_input_bytes_per_sample, 2),
        "fp16_weight_bytes_total": fp16_weight_bytes,
        "fp16_input_bytes_per_sample": fp16_input_bytes_per_sample,
        "lop3_effective_input_gbps": round(lop3_cold_dram_gbps, 1),
    }
    print(
        f"Cold LOP3-NET  : {cold_result['lop3_cold_us']:.2f} us -> {cold_result['lop3_cold_Msps']:.1f} M/s "
        f"(0 B weights + {lop3_input_bytes_per_sample:.1f} B/sample inputs = {lop3_cold_dram_gbps:.1f} GB/s)"
    )
    print(
        f"Cold cuBLAS FP16: {cold_result['cpp_fp16_cold_us']:.2f} us -> {cold_result['cpp_fp16_cold_Msps']:.1f} M/s "
        f"| Cold Speedup = {cold_result['cold_speedup_vs_cpp_fp16']:.2f}x"
    )

    del ring_lop3, ring_fp16
    torch.cuda.empty_cache()

    # =====================================================================
    # PHASE 2: CO-EXECUTION CONTENTION DUEL ON GPU 3 (LLM DECODE + SIDECAR)
    # =====================================================================
    print("\n--- CO-EXECUTION CONTENTION DUEL (256 MB LLM Decode Stream A + Classifier Stream B on GPU 3) ---")
    llm_bytes = 256 * 1024 * 1024
    n_vec4 = llm_bytes // 16
    d_llm_w = torch.empty(llm_bytes // 4, dtype=torch.float32, device="cuda")
    d_llm_w.normal_()
    d_llm_out = torch.empty(328 * 256, dtype=torch.float32, device="cuda")

    stream_llm = torch.cuda.Stream()
    stream_cls = torch.cuda.Stream()

    cpp.launch_llm(d_llm_w.data_ptr(), d_llm_out.data_ptr(), n_vec4, 20, stream_llm.cuda_stream)
    torch.cuda.synchronize()

    llm_reps = 120
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record(stream_llm)
    cpp.launch_llm(d_llm_w.data_ptr(), d_llm_out.data_ptr(), n_vec4, llm_reps, stream_llm.cuda_stream)
    e1.record(stream_llm)
    torch.cuda.synchronize()
    solo_ms = e0.elapsed_time(e1)
    solo_gbps = (llm_bytes * llm_reps) / (solo_ms * 1e-3) / 1e9

    b_co = 4096
    w_co = b_co // 32
    nw_co = w_co // 32
    dx_co_lop3 = torch.randint(0, 2**31 - 1, (nw_co, in_dim, 32), dtype=torch.int32, device="cuda")
    dp_co_lop3 = torch.zeros((4, w_co), dtype=torch.int32, device="cuda")
    dx_co_fp16 = torch.randn((b_co, 784), dtype=torch.float16, device="cuda")
    da1_co = torch.empty((b_co, h1), dtype=torch.float16, device="cuda")
    da2_co = torch.empty((b_co, h2), dtype=torch.float16, device="cuda")
    dlog_co = torch.empty((b_co, 10), dtype=torch.float16, device="cuda")
    dpred_co = torch.empty(b_co, dtype=torch.uint8, device="cuda")

    cls_launches = 120
    e_a0, e_a1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e_b0, e_b1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    # Matched-work co-execution (491,520 images classified alongside 30.7 GB LLM decode stream!)
    torch.cuda.synchronize()
    e_a0.record(stream_llm)
    e_b0.record(stream_cls)
    cpp.launch_llm(d_llm_w.data_ptr(), d_llm_out.data_ptr(), n_vec4, llm_reps, stream_llm.cuda_stream)
    kernel.launch_fast_on_stream(dx_co_lop3.data_ptr(), dp_co_lop3.data_ptr(), w_co, 128, cls_launches, stream_cls.cuda_stream)
    e_a1.record(stream_llm)
    e_b1.record(stream_cls)
    torch.cuda.synchronize()

    co_lop3_llm_ms = e_a0.elapsed_time(e_a1)
    co_lop3_cls_ms = e_b0.elapsed_time(e_b1)
    co_lop3_llm_gbps = (llm_bytes * llm_reps) / (co_lop3_llm_ms * 1e-3) / 1e9
    co_lop3_retention = 100.0 * co_lop3_llm_gbps / solo_gbps
    co_lop3_sps = (b_co * cls_launches) / (co_lop3_llm_ms * 1e-3)

    torch.cuda.synchronize()
    e_a0.record(stream_llm)
    e_b0.record(stream_cls)
    cpp.launch_llm(d_llm_w.data_ptr(), d_llm_out.data_ptr(), n_vec4, llm_reps, stream_llm.cuda_stream)
    cpp.mlp_launch(
        cpp_mlp, dx_co_fp16.data_ptr(), da1_co.data_ptr(), da2_co.data_ptr(), dlog_co.data_ptr(), dpred_co.data_ptr(),
        b_co, cls_launches, stream_cls.cuda_stream
    )
    e_a1.record(stream_llm)
    e_b1.record(stream_cls)
    torch.cuda.synchronize()

    co_fp16_llm_ms = e_a0.elapsed_time(e_a1)
    co_fp16_cls_ms = e_b0.elapsed_time(e_b1)
    co_fp16_llm_gbps = (llm_bytes * llm_reps) / (co_fp16_llm_ms * 1e-3) / 1e9
    co_fp16_retention = 100.0 * co_fp16_llm_gbps / solo_gbps
    co_fp16_sps = (b_co * cls_launches) / (co_fp16_llm_ms * 1e-3)

    # Heavy stress co-execution (3.0M+ images alongside LLM decode!)
    lop3_stress_launches = 1000
    torch.cuda.synchronize()
    e_a0.record(stream_llm)
    e_b0.record(stream_cls)
    cpp.launch_llm(d_llm_w.data_ptr(), d_llm_out.data_ptr(), n_vec4, llm_reps, stream_llm.cuda_stream)
    kernel.launch_fast_on_stream(dx_co_lop3.data_ptr(), dp_co_lop3.data_ptr(), w_co, 128, lop3_stress_launches, stream_cls.cuda_stream)
    e_a1.record(stream_llm)
    e_b1.record(stream_cls)
    torch.cuda.synchronize()
    stress_lop3_llm_ms = e_a0.elapsed_time(e_a1)
    stress_lop3_cls_ms = e_b0.elapsed_time(e_b1)
    stress_lop3_llm_gbps = (llm_bytes * llm_reps) / (stress_lop3_llm_ms * 1e-3) / 1e9
    stress_lop3_ret = 100.0 * stress_lop3_llm_gbps / solo_gbps
    stress_lop3_sps = (b_co * lop3_stress_launches) / (max(stress_lop3_llm_ms, stress_lop3_cls_ms) * 1e-3)

    fp16_stress_launches = 500
    torch.cuda.synchronize()
    e_a0.record(stream_llm)
    e_b0.record(stream_cls)
    cpp.launch_llm(d_llm_w.data_ptr(), d_llm_out.data_ptr(), n_vec4, llm_reps, stream_llm.cuda_stream)
    cpp.mlp_launch(
        cpp_mlp, dx_co_fp16.data_ptr(), da1_co.data_ptr(), da2_co.data_ptr(), dlog_co.data_ptr(), dpred_co.data_ptr(),
        b_co, fp16_stress_launches, stream_cls.cuda_stream
    )
    e_a1.record(stream_llm)
    e_b1.record(stream_cls)
    torch.cuda.synchronize()
    stress_fp16_llm_ms = e_a0.elapsed_time(e_a1)
    stress_fp16_cls_ms = e_b0.elapsed_time(e_b1)
    stress_fp16_llm_gbps = (llm_bytes * llm_reps) / (stress_fp16_llm_ms * 1e-3) / 1e9
    stress_fp16_ret = 100.0 * stress_fp16_llm_gbps / solo_gbps
    stress_fp16_sps = (b_co * fp16_stress_launches) / (max(stress_fp16_llm_ms, stress_fp16_cls_ms) * 1e-3)

    coexec = {
        "llm_slab_mb": 256,
        "llm_reps": llm_reps,
        "solo_llm_ms": round(solo_ms, 2),
        "solo_llm_gbps": round(solo_gbps, 1),
        "matched_work_samples": b_co * cls_launches,
        "co_lop3_llm_ms": round(co_lop3_llm_ms, 2),
        "co_lop3_cls_ms": round(co_lop3_cls_ms, 2),
        "co_lop3_llm_gbps": round(co_lop3_llm_gbps, 1),
        "co_lop3_llm_retention_pct": round(co_lop3_retention, 2),
        "co_lop3_sidecar_Msps": round(co_lop3_sps / 1e6, 1),
        "co_fp16_llm_ms": round(co_fp16_llm_ms, 2),
        "co_fp16_cls_ms": round(co_fp16_cls_ms, 2),
        "co_fp16_llm_gbps": round(co_fp16_llm_gbps, 1),
        "co_fp16_llm_retention_pct": round(co_fp16_retention, 2),
        "co_fp16_sidecar_Msps": round(co_fp16_sps / 1e6, 1),
        "stress_lop3_samples": b_co * lop3_stress_launches,
        "stress_lop3_llm_gbps": round(stress_lop3_llm_gbps, 1),
        "stress_lop3_llm_retention_pct": round(stress_lop3_ret, 2),
        "stress_lop3_Msps": round(stress_lop3_sps / 1e6, 1),
        "stress_fp16_samples": b_co * fp16_stress_launches,
        "stress_fp16_llm_gbps": round(stress_fp16_llm_gbps, 1),
        "stress_fp16_llm_retention_pct": round(stress_fp16_ret, 2),
        "stress_fp16_Msps": round(stress_fp16_sps / 1e6, 1),
    }
    print(f"Solo LLM Decode (256MB stream)       : {solo_gbps:.1f} GB/s ({solo_ms:.2f} ms)")
    print(f"LLM + LOP3-NET  ({b_co*cls_launches:,} imgs) : LLM {co_lop3_llm_gbps:.1f} GB/s ({co_lop3_retention:.2f}% retained!) | sidecar {co_lop3_cls_ms:.2f} ms")
    print(f"LLM + FP16 MLP  ({b_co*cls_launches:,} imgs) : LLM {co_fp16_llm_gbps:.1f} GB/s ({co_fp16_retention:.2f}% retained)  | sidecar {co_fp16_cls_ms:.2f} ms")
    print(f"STRESS LLM+LOP3 ({b_co*lop3_stress_launches:,} imgs): LLM {stress_lop3_llm_gbps:.1f} GB/s ({stress_lop3_ret:.2f}% retained) | LOP3 {stress_lop3_sps/1e6:.1f} M/s")
    print(f"STRESS LLM+FP16 ({b_co*fp16_stress_launches:,} imgs): LLM {stress_fp16_llm_gbps:.1f} GB/s ({stress_fp16_ret:.2f}% retained) | FP16 {stress_fp16_sps/1e6:.1f} M/s")

    # =====================================================================
    # PHASE 2B: nvidia-smi dmon TELEMETRY (SM% vs MEM% utilization on GPU 3)
    # =====================================================================
    print("\n--- nvidia-smi dmon LIVE TELEMETRY (GPU 3: SM% vs MEM%) ---")
    def sample_dmon(run_fn, seconds: float = 4.0) -> Dict[str, float]:
        proc = subprocess.Popen(
            ["nvidia-smi", "dmon", "-i", "3", "-s", "u", "-d", "1", "-c", str(int(seconds) + 1)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            run_fn()
        torch.cuda.synchronize()
        out, _ = proc.communicate(timeout=10)
        sms, mems = [], []
        for line in out.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 3 and parts[0] == "3":
                try:
                    sms.append(int(parts[1]))
                    mems.append(int(parts[2]))
                except ValueError:
                    pass
        if len(sms) >= 3:
            sms, mems = sms[1:-1], mems[1:-1]
        return {
            "sm_pct_mean": round(float(np.mean(sms)) if sms else 0.0, 1),
            "mem_pct_mean": round(float(np.mean(mems)) if mems else 0.0, 1),
            "samples": list(zip(sms, mems)),
        }

    dmon_lop3_4k = sample_dmon(
        lambda: kernel.launch_fast_on_stream(dx_co_lop3.data_ptr(), dp_co_lop3.data_ptr(), w_co, 128, 400, 0),
        seconds=4.0,
    )
    dmon_fp16_4k = sample_dmon(
        lambda: cpp.mlp_launch(cpp_mlp, dx_co_fp16.data_ptr(), da1_co.data_ptr(), da2_co.data_ptr(), dlog_co.data_ptr(), dpred_co.data_ptr(), b_co, 80, 0),
        seconds=4.0,
    )
    print(f"dmon LOP3-NET  (B=4096): SM={dmon_lop3_4k['sm_pct_mean']}% | MEM_BW={dmon_lop3_4k['mem_pct_mean']}% {dmon_lop3_4k['samples']}")
    print(f"dmon FP16 MLP  (B=4096): SM={dmon_fp16_4k['sm_pct_mean']}% | MEM_BW={dmon_fp16_4k['mem_pct_mean']}% {dmon_fp16_4k['samples']}")

    # =====================================================================
    # PHASE 2C: HONEST NCU PERMISSION PROBE
    # =====================================================================
    probe_cmd = [
        NCU_BIN,
        "--metrics", "dram__bytes.sum,sm__inst_executed.sum",
        sys.executable,
        "-c",
        f"import torch; x=torch.ones(1024,device='cuda'); y=x+x; torch.cuda.synchronize(); print('probe_ready')",
    ]
    res_ncu = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=30)
    ncu_probe = {
        "returncode": res_ncu.returncode,
        "permitted": (res_ncu.returncode == 0 and "ERR_NVGPUCTRPERM" not in (res_ncu.stdout + res_ncu.stderr)),
        "output_excerpt": (res_ncu.stdout + "\n" + res_ncu.stderr).strip()[:600],
    }
    print(f"NCU probe permitted={ncu_probe['permitted']} (rc={ncu_probe['returncode']})")

    cpp.mlp_destroy(cpp_mlp)

    out = {
        "dataset": dataset_name,
        "matched_mlp_key": mlp_key,
        "matched_mlp_hidden": list(hidden),
        "lop3_acc": lop3_sum["test_gpu_acc"],
        "mlp_fp16_acc": mlp_info[mlp_key]["acc_fp16"],
        "all_mlp_baselines": mlp_info,
        "lop3_weight_vram_bytes": 0,
        "mlp_fp16_weight_vram_bytes": mlp_info[mlp_key]["fp16_weight_bytes"],
        "batch_benchmarks": rows,
        "cold_dram_streaming": cold_result,
        "coexecution_duel": coexec,
        "dmon_telemetry": {
            "lop3_b4096": dmon_lop3_4k,
            "fp16_mlp_b4096": dmon_fp16_4k,
        },
        "ncu_probe": ncu_probe,
    }
    out_file = run_dir / f"benchmark_profile_{mlp_key}.json"
    out_file.write_text(json.dumps(out, indent=2))
    (run_dir / "benchmark_profile.json").write_text(json.dumps(out, indent=2))
    print(f"Saved {out_file}")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--mlp-key", default="mlp_small")
    args = p.parse_args()
    run_benchmark_suite(Path(args.run_dir), args.dataset, args.mlp_key)


if __name__ == "__main__":
    main()

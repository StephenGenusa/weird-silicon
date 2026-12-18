"""
LOP3-NET Automatic PyTorch -> SM86 CUDA/PTX lop3.b32 Compiler.
Compiles a trained MultiBranchLOP3Net directly into SM86 LOP3.LUT instructions
living inside the GPU L1 Instruction Cache with 0 bytes of weight VRAM.
MIT License.
"""
from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from .layers import MultiBranchLOP3Net


def resolve_cuda_tool(name: str, env_var: Optional[str] = None) -> str:
    """Resolve a CUDA CLI tool via env override, CUDA_HOME/CUDA_PATH, PATH, or /usr/local/cuda."""
    if env_var:
        override = os.environ.get(env_var)
        if override:
            return override
    for home_var in ("CUDA_HOME", "CUDA_PATH"):
        home = os.environ.get(home_var)
        if home:
            cand = Path(home) / "bin" / name
            if cand.is_file():
                return str(cand)
    found = shutil.which(name)
    if found:
        return found
    default_cand = Path("/usr/local/cuda/bin") / name
    if default_cand.is_file():
        return str(default_cand)
    return name


NVCC_BIN = resolve_cuda_tool("nvcc", "LOP3_NVCC")
CUOBJDUMP_BIN = resolve_cuda_tool("cuobjdump", "LOP3_CUOBJDUMP")


@dataclass
class SassStats:
    kernel_name: str
    total_instructions: int
    code_bytes: int
    l1_icache_bytes: int
    fits_l1_icache: bool
    opcode_counts: Dict[str, int]
    lop3_count: int
    ldg_count: int
    stg_count: int
    stl_count: int
    ldl_count: int
    lds_count: int
    sts_count: int
    ldc_count: int
    weight_ldg_count: int
    registers_per_thread: int
    spill_stores_bytes: int
    spill_loads_bytes: int
    stack_frame_bytes: int
    cmem_user_bytes: int
    gmem_bytes: int
    sass_excerpt: str = ""


class _CSAEmitter:
    """Emits pure PTX lop3.b32 Carry-Save Adder / popcount / bit-sliced argmax."""

    def __init__(self) -> None:
        self._tmp_id = 0
        self.lines: List[str] = []

    def tmp(self, prefix: str = "t") -> str:
        name = f"{prefix}{self._tmp_id}"
        self._tmp_id += 1
        return name

    def emit(self, line: str) -> None:
        self.lines.append(line)

    def lop3(self, a: str, b: str, c: str, imm8: int, dst: Optional[str] = None) -> str:
        if dst is None:
            dst = self.tmp("u")
            self.emit(f"    uint32_t {dst};")
        self.emit(
            f'    asm("lop3.b32 %0, %1, %2, %3, {imm8};" : "=r"({dst}) : "r"({a}), "r"({b}), "r"({c}));'
        )
        return dst

    def full_adder(self, x: str, y: str, z: str) -> Tuple[str, str]:
        s = self.lop3(x, y, z, 0x96)  # x ^ y ^ z
        c = self.lop3(x, y, z, 0xE8)  # maj(x, y, z)
        return s, c

    def half_adder(self, x: str, y: str) -> Tuple[str, str]:
        s = self.tmp("hs")
        c = self.tmp("hc")
        self.emit(f"    uint32_t {s} = {x} ^ {y};")
        self.emit(f"    uint32_t {c} = {x} & {y};")
        return s, c

    def popcount_bits(self, bits: List[str]) -> List[str]:
        """Exact Wallace/CSA tree popcount of len(bits) 1-bit slices -> bit-sliced integer."""
        cols: Dict[int, List[str]] = {0: list(bits)}
        b = 0
        while True:
            cur = cols.get(b, [])
            if not cur:
                if all(k <= b for k in cols):
                    break
                b += 1
                continue
            while len(cur) >= 3:
                x, y, z = cur.pop(), cur.pop(), cur.pop()
                s, c = self.full_adder(x, y, z)
                cur.append(s)
                cols.setdefault(b + 1, []).append(c)
            while len(cur) >= 2:
                x, y = cur.pop(), cur.pop()
                s, c = self.half_adder(x, y)
                cur.append(s)
                cols.setdefault(b + 1, []).append(c)
            cols[b] = cur
            b += 1
        max_b = max(cols.keys()) if cols else 0
        return [cols[i][0] if i in cols and cols[i] else "0u" for i in range(max_b + 1)]

    def add_into_acc(
        self,
        acc_names: List[str],
        val_names: List[str],
        prev_max: int,
        add_max: int,
    ) -> None:
        """Add bit-sliced val_names (0..add_max) into acc_names (0..prev_max)."""
        if prev_max == 0:
            for i, v in enumerate(val_names):
                self.emit(f"    {acc_names[i]} = {v};")
            return

        new_max = prev_max + add_max
        out_bits = new_max.bit_length()
        prev_bits = prev_max.bit_length()
        carry: Optional[str] = None

        for i in range(out_bits):
            has_a = i < prev_bits
            has_v = i < len(val_names) and val_names[i] != "0u"
            is_last = i == out_bits - 1

            inputs: List[str] = []
            if has_a:
                inputs.append(acc_names[i])
            if has_v:
                inputs.append(val_names[i])
            if carry is not None:
                inputs.append(carry)

            if len(inputs) == 0:
                carry = None
            elif len(inputs) == 1:
                if inputs[0] != acc_names[i]:
                    self.emit(f"    {acc_names[i]} = {inputs[0]};")
                carry = None
            elif len(inputs) == 2:
                if is_last:
                    self.emit(f"    {acc_names[i]} = {inputs[0]} ^ {inputs[1]};")
                    carry = None
                else:
                    s, c = self.half_adder(inputs[0], inputs[1])
                    self.emit(f"    {acc_names[i]} = {s};")
                    carry = c
            else:
                if is_last:
                    s = self.lop3(inputs[0], inputs[1], inputs[2], 0x96)
                    self.emit(f"    {acc_names[i]} = {s};")
                    carry = None
                else:
                    s, c = self.full_adder(inputs[0], inputs[1], inputs[2])
                    self.emit(f"    {acc_names[i]} = {s};")
                    carry = c


def _generate_network_body(model: MultiBranchLOP3Net) -> Tuple[str, int, int]:
    """
    Emit the pure-register LOP3.LUT body for all branches + CSA class vote accumulators.
    Returns (code_body, acc_bits, idx_bits).
    """
    num_classes = model.num_classes
    max_votes = model.max_votes_per_class()
    acc_bits = max(1, max_votes.bit_length())
    idx_bits = max(1, (num_classes - 1).bit_length())

    em = _CSAEmitter()
    acc: List[List[str]] = []
    for c in range(num_classes):
        row = []
        for b in range(acc_bits):
            name = f"acc_{c}_{b}"
            row.append(name)
            em.emit(f"    uint32_t {name} = 0u;")
        acc.append(row)

    max_width = max(
        [br.k_in for br in model.branches]
        + [layer.out_dim for br in model.branches for layer in br.layers]
    )
    em.emit("    // Ping-pong activation register banks (reused across branches, 0 spills)")
    for i in range(max_width):
        em.emit(f"    uint32_t r{i}, s{i};")

    prev_max = 0
    for b_idx, br in enumerate(model.branches):
        if b_idx > 0:
            em.emit('    asm volatile("" ::: "memory");')
        em.emit(f"    // ===== Branch {b_idx} (direct={br.direct_input}, k_in={br.k_in}, depth={br.depth}) =====")
        if br.direct_input:
            # Layer 0 reads 3 input bits directly from warp-tiled input buffer -> into s0..s{width-1}
            l0 = br.layers[0]
            wa0 = l0.wire_a.detach().cpu().numpy().tolist()
            wb0 = l0.wire_b.detach().cpu().numpy().tolist()
            wc0 = l0.wire_c.detach().cpu().numpy().tolist()
            imm0 = l0.export_imm8().tolist()
            em.emit(f"    // Branch {b_idx} Layer 0 direct-3in ({l0.out_dim} LOP3.LUT gates)")
            for g in range(l0.out_dim):
                em.emit(f"    {{ uint32_t da = base[{wa0[g] * 32}], db = base[{wb0[g] * 32}], dc = base[{wc0[g] * 32}];")
                em.lop3("da", "db", "dc", int(imm0[g]), dst=f"s{g}")
                em.emit("    }")
            src_pfx, dst_pfx = "s", "r"
            start_l = 1
        else:
            in_idx = br.input_indices.detach().cpu().numpy().tolist()
            for i, feat_idx in enumerate(in_idx):
                em.emit(f"    r{i} = base[{feat_idx * 32}];")
            src_pfx, dst_pfx = "r", "s"
            start_l = 0

        for l_idx in range(start_l, len(br.layers)):
            layer = br.layers[l_idx]
            wa = layer.wire_a.detach().cpu().numpy().tolist()
            wb = layer.wire_b.detach().cpu().numpy().tolist()
            wc = layer.wire_c.detach().cpu().numpy().tolist()
            imm8 = layer.export_imm8().tolist()
            em.emit(f"    // Branch {b_idx} Layer {l_idx} ({layer.out_dim} LOP3.LUT gates)")
            for g in range(layer.out_dim):
                em.lop3(
                    f"{src_pfx}{wa[g]}",
                    f"{src_pfx}{wb[g]}",
                    f"{src_pfx}{wc[g]}",
                    int(imm8[g]),
                    dst=f"{dst_pfx}{g}",
                )
            src_pfx, dst_pfx = dst_pfx, src_pfx

        v_per_c = br.votes_per_class
        em.emit(f"    // Branch {b_idx} CSA bit-sliced vote accumulation ({v_per_c} votes/class)")
        for c in range(num_classes):
            bits = [f"{src_pfx}{c * v_per_c + v}" for v in range(v_per_c)]
            val_vars = em.popcount_bits(bits)
            em.add_into_acc(acc[c], val_vars, prev_max=prev_max, add_max=v_per_c)
        prev_max += v_per_c

    em.emit("    // ===== Bit-sliced LOP3.LUT argmax (32 samples in parallel) =====")
    for b in range(acc_bits):
        em.emit(f"    uint32_t best_v_{b} = {acc[0][b]};")
    for k in range(idx_bits):
        em.emit(f"    uint32_t best_i_{k} = 0u;")

    for c in range(1, num_classes):
        em.emit(f"    // Compare class {c} > best")
        gt = em.tmp("gt")
        em.emit(f"    uint32_t {gt} = {acc[c][0]} & ~best_v_0;")
        for b in range(1, acc_bits):
            em.lop3(acc[c][b], f"best_v_{b}", gt, 0xB2, dst=gt)
        if c < num_classes - 1:
            for b in range(acc_bits):
                em.lop3(gt, acc[c][b], f"best_v_{b}", 0xCA, dst=f"best_v_{b}")
        for k in range(idx_bits):
            if (c >> k) & 1:
                em.emit(f"    best_i_{k} |= {gt};")
            else:
                em.emit(f"    best_i_{k} &= ~{gt};")

    return "\n".join(em.lines), acc_bits, idx_bits


def generate_cuda_source(model: MultiBranchLOP3Net, kernel_prefix: str = "lop3_net") -> str:
    """Generate complete MIT-licensed CUDA source with 0 weight arrays."""
    body, acc_bits, idx_bits = _generate_network_body(model)
    num_classes = model.num_classes
    total_gates = model.total_gates()

    vote_unpack_lines = [
        "    if (out_votes != nullptr) {",
        "        for (int lane = 0; lane < 32; ++lane) {",
        "            int s_idx = w * 32 + lane;",
        "            if (s_idx >= num_samples) break;",
        f"            uint16_t* row = out_votes + (size_t)s_idx * {num_classes};",
    ]
    for c in range(num_classes):
        terms = " | ".join(f"(((acc_{c}_{b} >> lane) & 1u) << {b})" for b in range(acc_bits))
        vote_unpack_lines.append(f"            row[{c}] = (uint16_t)({terms});")
    vote_unpack_lines.append("        }")
    vote_unpack_lines.append("    }")
    vote_unpack = "\n".join(vote_unpack_lines)

    store_pred_bits = "\n".join(
        f"    out_pred_bits[(size_t){k} * stride + (size_t)w] = best_i_{k};"
        for k in range(idx_bits)
    )

    store_pred_u8_lines = [
        "    // Unpack 4-bit class IDs to uint8_t[32] via 8 coalesced uint32 stores",
        "    uint32_t* out32 = reinterpret_cast<uint32_t*>(out_pred_u8 + (size_t)w * 32);",
        "    #pragma unroll",
        "    for (int g = 0; g < 8; ++g) {",
        "        uint32_t pack = 0u;",
        "        #pragma unroll",
        "        for (int j = 0; j < 4; ++j) {",
        "            int lane = g * 4 + j;",
        "            uint32_t cls = "
        + " | ".join(f"(((best_i_{k} >> lane) & 1u) << {k})" for k in range(idx_bits))
        + ";",
        "            pack |= (cls << (j * 8));",
        "        }",
        "        if (w * 32 + g * 4 + 3 < num_samples) {",
        "            out32[g] = pack;",
        "        } else {",
        "            for (int j = 0; j < 4; ++j) {",
        "                int s_idx = w * 32 + g * 4 + j;",
        "                if (s_idx < num_samples) out_pred_u8[s_idx] = (uint8_t)((pack >> (j * 8)) & 0xFFu);",
        "            }",
        "        }",
        "    }",
    ]
    store_pred_u8 = "\n".join(store_pred_u8_lines)

    src = f"""// Auto-generated LOP3-NET SM86 CUDA kernel (MIT License)
// Total neural LOP3.LUT gates: {total_gates}
// Branches: {model.num_branches} | k_in: {model.k_in} | width: {model.width} | depth: {model.depth}
// Weight VRAM allocated: 0 bytes (all truth tables baked into LOP3.LUT imm8 operands)

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

extern "C" __global__ void {kernel_prefix}_infer_fast(
    const uint32_t* __restrict__ x_bits,
    uint32_t* __restrict__ out_pred_bits,
    int num_words
) {{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= num_words) return;
    size_t stride = (size_t)num_words;
    const uint32_t* base = x_bits + (((size_t)(w >> 5) * (size_t){model.in_dim}u) << 5) + (size_t)(w & 31);

{body}

{store_pred_bits}
}}

extern "C" __global__ void {kernel_prefix}_infer_u8(
    const uint32_t* __restrict__ x_bits,
    uint8_t* __restrict__ out_pred_u8,
    int num_words,
    int num_samples
) {{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= num_words) return;
    const uint32_t* base = x_bits + (((size_t)(w >> 5) * (size_t){model.in_dim}u) << 5) + (size_t)(w & 31);

{body}

{store_pred_u8}
}}

extern "C" __global__ void {kernel_prefix}_infer_votes(
    const uint32_t* __restrict__ x_bits,
    uint16_t* __restrict__ out_votes,
    uint32_t* __restrict__ out_pred_bits,
    int num_words,
    int num_samples
) {{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= num_words) return;
    size_t stride = (size_t)num_words;
    const uint32_t* base = x_bits + (((size_t)(w >> 5) * (size_t){model.in_dim}u) << 5) + (size_t)(w & 31);

{body}

{store_pred_bits}
{vote_unpack}
}}

// Host C-API helpers (zero weight allocations!)
extern "C" int {kernel_prefix}_run_votes_host(
    const uint32_t* h_x_bits,
    int n_in,
    int num_words,
    int num_samples,
    uint16_t* h_out_votes,
    uint32_t* h_out_pred_bits,
    int block_size
) {{
    uint32_t* d_x = nullptr;
    uint16_t* d_votes = nullptr;
    uint32_t* d_pred = nullptr;
    size_t num_warps = ((size_t)num_words + 31u) >> 5;
    size_t x_bytes = num_warps * (size_t)n_in * 32u * sizeof(uint32_t);
    size_t v_bytes = (size_t)num_samples * {num_classes} * sizeof(uint16_t);
    size_t p_bytes = (size_t){idx_bits} * (size_t)num_words * sizeof(uint32_t);

    cudaError_t err;
    if ((err = cudaMalloc(&d_x, x_bytes)) != cudaSuccess) return (int)err;
    if ((err = cudaMalloc(&d_votes, v_bytes)) != cudaSuccess) {{ cudaFree(d_x); return (int)err; }}
    if ((err = cudaMalloc(&d_pred, p_bytes)) != cudaSuccess) {{ cudaFree(d_x); cudaFree(d_votes); return (int)err; }}

    cudaMemcpy(d_x, h_x_bits, x_bytes, cudaMemcpyHostToDevice);
    int grid = (num_words + block_size - 1) / block_size;
    {kernel_prefix}_infer_votes<<<grid, block_size>>>(d_x, d_votes, d_pred, num_words, num_samples);
    err = cudaDeviceSynchronize();
    if (err == cudaSuccess) {{
        cudaMemcpy(h_out_votes, d_votes, v_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_out_pred_bits, d_pred, p_bytes, cudaMemcpyDeviceToHost);
    }}
    cudaFree(d_x);
    cudaFree(d_votes);
    cudaFree(d_pred);
    return (int)err;
}}

extern "C" float {kernel_prefix}_bench_fast_ms(
    const uint32_t* d_x_bits,
    uint32_t* d_out_pred_bits,
    int num_words,
    int block_size,
    int warmup,
    int iters,
    cudaStream_t stream
) {{
    int grid = (num_words + block_size - 1) / block_size;
    for (int i = 0; i < warmup; ++i) {{
        {kernel_prefix}_infer_fast<<<grid, block_size, 0, stream>>>(d_x_bits, d_out_pred_bits, num_words);
    }}
    cudaStreamSynchronize(stream);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0, stream);
    for (int i = 0; i < iters; ++i) {{
        {kernel_prefix}_infer_fast<<<grid, block_size, 0, stream>>>(d_x_bits, d_out_pred_bits, num_words);
    }}
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return ms / (float)iters;
}}

extern "C" float {kernel_prefix}_bench_u8_ms(
    const uint32_t* d_x_bits,
    uint8_t* d_out_pred_u8,
    int num_words,
    int num_samples,
    int block_size,
    int warmup,
    int iters,
    cudaStream_t stream
) {{
    int grid = (num_words + block_size - 1) / block_size;
    for (int i = 0; i < warmup; ++i) {{
        {kernel_prefix}_infer_u8<<<grid, block_size, 0, stream>>>(d_x_bits, d_out_pred_u8, num_words, num_samples);
    }}
    cudaStreamSynchronize(stream);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0, stream);
    for (int i = 0; i < iters; ++i) {{
        {kernel_prefix}_infer_u8<<<grid, block_size, 0, stream>>>(d_x_bits, d_out_pred_u8, num_words, num_samples);
    }}
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return ms / (float)iters;
}}

extern "C" void {kernel_prefix}_launch_fast_stream(
    const uint32_t* d_x_bits,
    uint32_t* d_out_pred_bits,
    int num_words,
    int block_size,
    int reps,
    void* stream_ptr
) {{
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    int grid = (num_words + block_size - 1) / block_size;
    for (int i = 0; i < reps; ++i) {{
        {kernel_prefix}_infer_fast<<<grid, block_size, 0, stream>>>(d_x_bits, d_out_pred_bits, num_words);
    }}
}}
"""
    return src


def _parse_ptxas_info(ptxas_log: str, kernel_name: str) -> Dict[str, int]:
    info = {
        "registers": 0,
        "stack_frame": 0,
        "spill_stores": 0,
        "spill_loads": 0,
        "cmem0": 0,
        "cmem_user": 0,
        "gmem": 0,
    }
    lines = ptxas_log.splitlines()
    active = False
    for line in lines:
        if "Compiling entry function" in line:
            active = f"'{kernel_name}'" in line
            continue
        if not active:
            continue
        m_reg = re.search(r"Used\s+(\d+)\s+registers", line)
        if m_reg:
            info["registers"] = int(m_reg.group(1))
        m_stk = re.search(
            r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads",
            line,
        )
        if m_stk:
            info["stack_frame"] = int(m_stk.group(1))
            info["spill_stores"] = int(m_stk.group(2))
            info["spill_loads"] = int(m_stk.group(3))
        m_cm0 = re.search(r"(\d+)\s+bytes cmem\[0\]", line)
        if m_cm0:
            info["cmem0"] = int(m_cm0.group(1))
        for m_cm in re.finditer(r"(\d+)\s+bytes cmem\[(\d+)\]", line):
            bank = int(m_cm.group(2))
            if bank != 0:
                info["cmem_user"] += int(m_cm.group(1))
        m_gm = re.search(r"(\d+)\s+bytes gmem", line)
        if m_gm:
            info["gmem"] = int(m_gm.group(1))
    return info


_REG_RE = re.compile(r"\b(U?R\d+)\b")
_MEM_BASE_RE = re.compile(r"\[([A-Z]*R\d+)(?:\.\d+)?(?:\s*[+-]\s*0x[0-9a-fA-F]+|\s*[+-]\s*\d+)?\]")
_PTR_DERIVE_PREFIXES = ("LEA", "MOV", "IADD", "IADD3", "IMAD", "ULDC", "UMOV", "ULEA", "UIADD", "UIADD3", "UIMAD")


def _count_non_input_ldgs(inst_lines: List[str]) -> int:
    """Count LDG/LD instructions whose base address register is not derived from kernel arg 0 (c[0x0][0x160])."""
    input_ptr_regs = set()
    non_input_ldgs = 0
    inst_re = re.compile(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?P\d+\s+)?([A-Z0-9_.]+)(?:\s+(.*?))?\s*;")

    for line in inst_lines:
        m = inst_re.search(line)
        if not m:
            continue
        op = m.group(1)
        operands = m.group(2) or ""
        parts = [p.strip() for p in operands.split(",")] if operands else []

        is_ldg = op == "LDG" or op.startswith("LDG.") or op == "LD" or op.startswith("LD.")
        if is_ldg:
            mem_m = _MEM_BASE_RE.search(operands)
            base_reg = mem_m.group(1) if mem_m else None
            if base_reg is None or base_reg not in input_ptr_regs:
                non_input_ldgs += 1
            # Destination register of LDG now holds loaded data, not a pointer.
            if parts:
                dst_m = _REG_RE.search(parts[0])
                if dst_m:
                    input_ptr_regs.discard(dst_m.group(1))
            continue

        if not parts:
            continue
        dst_m = _REG_RE.search(parts[0])
        if not dst_m:
            continue
        dst_reg = dst_m.group(1)
        src_text = ",".join(parts[1:])
        src_regs = set(_REG_RE.findall(src_text))
        derives_from_arg0 = ("c[0x0][0x160]" in src_text) or (
            any(op == p or op.startswith(p + ".") for p in _PTR_DERIVE_PREFIXES)
            and bool(src_regs & input_ptr_regs)
        )
        if derives_from_arg0:
            input_ptr_regs.add(dst_reg)
        else:
            input_ptr_regs.discard(dst_reg)

    return non_input_ldgs


def analyze_sass_text(full_sass: str, ptxas_log: str, kernel_name: str) -> Tuple[SassStats, str]:
    """Parse cuobjdump -sass text and extract exact instruction census & non-input LDG count."""
    section_lines: List[str] = []
    in_fn = False
    for line in full_sass.splitlines():
        if f"Function : {kernel_name}" in line:
            in_fn = True
            section_lines.append(line)
            continue
        if in_fn:
            if line.strip().startswith("Function : "):
                break
            section_lines.append(line)

    opcode_counts: Dict[str, int] = {}
    inst_lines: List[str] = []
    max_addr = 0
    inst_re = re.compile(r"/\*([0-9a-fA-F]+)\*/\s+(?:@!?P\d+\s+)?([A-Z0-9_.]+)")
    for line in section_lines:
        m = inst_re.search(line)
        if m:
            addr = int(m.group(1), 16)
            if addr > max_addr:
                max_addr = addr
            op = m.group(2)
            opcode_counts[op] = opcode_counts.get(op, 0) + 1
            inst_lines.append(line.strip())

    total_insts = sum(opcode_counts.values())
    code_bytes = (max_addr + 16) if total_insts > 0 else 0

    def count_prefix(pfx: str) -> int:
        return sum(v for k, v in opcode_counts.items() if k == pfx or k.startswith(pfx + "."))

    lop3_cnt = count_prefix("LOP3")
    ldg_cnt = count_prefix("LDG") + count_prefix("LD")
    stg_cnt = count_prefix("STG")
    stl_cnt = count_prefix("STL")
    ldl_cnt = count_prefix("LDL")
    lds_cnt = count_prefix("LDS")
    sts_cnt = count_prefix("STS")
    ldc_cnt = count_prefix("LDC")
    weight_ldg_cnt = _count_non_input_ldgs(inst_lines)

    ptxas_info = _parse_ptxas_info(ptxas_log, kernel_name)

    # Pick the densest 40-instruction window of pure LOP3.LUT instructions
    if len(inst_lines) >= 40:
        is_lop3 = [1 if "LOP3.LUT" in l else 0 for l in inst_lines]
        best_s, best_cnt = 0, -1
        cur = sum(is_lop3[:40])
        best_cnt = cur
        for s_i in range(1, len(inst_lines) - 39):
            cur += is_lop3[s_i + 39] - is_lop3[s_i - 1]
            if cur > best_cnt:
                best_cnt = cur
                best_s = s_i
        excerpt = "\n".join(inst_lines[best_s : best_s + 40])
    else:
        excerpt = "\n".join(inst_lines[:40])

    stats = SassStats(
        kernel_name=kernel_name,
        total_instructions=total_insts,
        code_bytes=code_bytes,
        l1_icache_bytes=128 * 1024,
        fits_l1_icache=(code_bytes <= 128 * 1024),
        opcode_counts=dict(sorted(opcode_counts.items(), key=lambda kv: -kv[1])),
        lop3_count=lop3_cnt,
        ldg_count=ldg_cnt,
        stg_count=stg_cnt,
        stl_count=stl_cnt,
        ldl_count=ldl_cnt,
        lds_count=lds_cnt,
        sts_count=sts_cnt,
        ldc_count=ldc_cnt,
        weight_ldg_count=weight_ldg_cnt,
        registers_per_thread=ptxas_info["registers"],
        spill_stores_bytes=ptxas_info["spill_stores"],
        spill_loads_bytes=ptxas_info["spill_loads"],
        stack_frame_bytes=ptxas_info["stack_frame"],
        cmem_user_bytes=ptxas_info["cmem_user"],
        gmem_bytes=ptxas_info["gmem"],
        sass_excerpt=excerpt,
    )
    return stats, "\n".join(section_lines)


def inspect_sass(cubin_path: Path, ptxas_log: str, kernel_name: str) -> Tuple[SassStats, str]:
    """Run cuobjdump -sass on cubin_path and extract exact instruction census."""
    cuobjdump_bin = resolve_cuda_tool("cuobjdump", "LOP3_CUOBJDUMP")
    res = subprocess.run(
        [cuobjdump_bin, "-sass", str(cubin_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return analyze_sass_text(res.stdout, ptxas_log, kernel_name)


class CompiledLOP3Kernel:
    """Wrapper around compiled SM86 LOP3-NET .so + .cubin."""

    def __init__(
        self,
        so_path: Path,
        cubin_path: Path,
        cu_path: Path,
        kernel_prefix: str,
        in_dim: int,
        num_classes: int,
        stats_fast: SassStats,
        stats_u8: SassStats,
        ptxas_log: str,
        full_sass_fast: str,
    ):
        self.so_path = so_path
        self.cubin_path = cubin_path
        self.cu_path = cu_path
        self.kernel_prefix = kernel_prefix
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.idx_bits = max(1, (num_classes - 1).bit_length())
        self.stats_fast = stats_fast
        self.stats_u8 = stats_u8
        self.ptxas_log = ptxas_log
        self.full_sass_fast = full_sass_fast
        self.lib = ctypes.CDLL(str(so_path))

        self._run_votes = getattr(self.lib, f"{kernel_prefix}_run_votes_host")
        self._run_votes.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        self._run_votes.restype = ctypes.c_int

        self._bench_fast = getattr(self.lib, f"{kernel_prefix}_bench_fast_ms")
        self._bench_fast.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self._bench_fast.restype = ctypes.c_float

        self._bench_u8 = getattr(self.lib, f"{kernel_prefix}_bench_u8_ms")
        self._bench_u8.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self._bench_u8.restype = ctypes.c_float

        self._launch_fast_stream = getattr(self.lib, f"{kernel_prefix}_launch_fast_stream")
        self._launch_fast_stream.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self._launch_fast_stream.restype = None

    def run_votes_np(
        self, x_packed: np.ndarray, num_samples: int, block_size: int = 128
    ) -> Tuple[np.ndarray, np.ndarray]:
        assert x_packed.dtype == np.uint32 and x_packed.flags["C_CONTIGUOUS"]
        assert x_packed.ndim == 3 and x_packed.shape[2] == 32
        num_warps, n_in, _ = x_packed.shape
        num_words = (num_samples + 31) // 32
        out_votes = np.zeros((num_samples, self.num_classes), dtype=np.uint16)
        out_pred_bits = np.zeros((self.idx_bits, num_words), dtype=np.uint32)
        rc = self._run_votes(
            x_packed.ctypes.data,
            int(n_in),
            int(num_words),
            int(num_samples),
            out_votes.ctypes.data,
            out_pred_bits.ctypes.data,
            int(block_size),
        )
        if rc != 0:
            raise RuntimeError(f"CUDA error code {rc} in {self.kernel_prefix}_run_votes_host")
        return out_votes, out_pred_bits

    def bench_fast_ms(
        self,
        d_x_ptr: int,
        d_pred_ptr: int,
        num_words: int,
        block_size: int = 128,
        warmup: int = 50,
        iters: int = 500,
        stream_ptr: int = 0,
    ) -> float:
        return float(
            self._bench_fast(
                ctypes.c_void_p(d_x_ptr),
                ctypes.c_void_p(d_pred_ptr),
                int(num_words),
                int(block_size),
                int(warmup),
                int(iters),
                ctypes.c_void_p(stream_ptr),
            )
        )

    def bench_u8_ms(
        self,
        d_x_ptr: int,
        d_pred_u8_ptr: int,
        num_words: int,
        num_samples: int,
        block_size: int = 128,
        warmup: int = 50,
        iters: int = 500,
        stream_ptr: int = 0,
    ) -> float:
        return float(
            self._bench_u8(
                ctypes.c_void_p(d_x_ptr),
                ctypes.c_void_p(d_pred_u8_ptr),
                int(num_words),
                int(num_samples),
                int(block_size),
                int(warmup),
                int(iters),
                ctypes.c_void_p(stream_ptr),
            )
        )

    def launch_fast_on_stream(
        self,
        d_x_ptr: int,
        d_pred_ptr: int,
        num_words: int,
        block_size: int,
        reps: int,
        stream_ptr: int,
    ) -> None:
        self._launch_fast_stream(
            ctypes.c_void_p(d_x_ptr),
            ctypes.c_void_p(d_pred_ptr),
            int(num_words),
            int(block_size),
            int(reps),
            ctypes.c_void_p(stream_ptr),
        )


def compile_lop3_net(
    model: MultiBranchLOP3Net,
    out_dir: str | Path,
    kernel_prefix: str = "lop3_brain",
    arch: str = "sm_86",
) -> CompiledLOP3Kernel:
    """Compile MultiBranchLOP3Net -> .cu -> .cubin + .so and verify SASS."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cu_path = out_dir / f"{kernel_prefix}.cu"
    cubin_path = out_dir / f"{kernel_prefix}.cubin"
    so_path = out_dir / f"{kernel_prefix}.so"
    sass_path = out_dir / f"{kernel_prefix}_sass.txt"

    src = generate_cuda_source(model, kernel_prefix=kernel_prefix)
    cu_path.write_text(src, encoding="utf-8")

    nvcc_bin = resolve_cuda_tool("nvcc", "LOP3_NVCC")
    res_cubin = subprocess.run(
        [
            nvcc_bin,
            f"-arch={arch}",
            "-O3",
            "--cubin",
            "--ptxas-options=-v",
            str(cu_path),
            "-o",
            str(cubin_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    ptxas_log = (res_cubin.stderr or "") + "\n" + (res_cubin.stdout or "")

    subprocess.run(
        [
            nvcc_bin,
            f"-arch={arch}",
            "-O3",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            str(cu_path),
            "-o",
            str(so_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    stats_fast, full_sass_fast = inspect_sass(cubin_path, ptxas_log, f"{kernel_prefix}_infer_fast")
    stats_u8, _ = inspect_sass(cubin_path, ptxas_log, f"{kernel_prefix}_infer_u8")
    sass_path.write_text(full_sass_fast, encoding="utf-8")

    return CompiledLOP3Kernel(
        so_path=so_path,
        cubin_path=cubin_path,
        cu_path=cu_path,
        kernel_prefix=kernel_prefix,
        in_dim=model.in_dim,
        num_classes=model.num_classes,
        stats_fast=stats_fast,
        stats_u8=stats_u8,
        ptxas_log=ptxas_log,
        full_sass_fast=full_sass_fast,
    )

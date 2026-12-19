#!/usr/bin/env python3
"""End-to-end live LLM text generation on Linux where adapted linear layers
are backed ZERO-COPY by a single read-only Linux mmap(PROT_READ, MAP_SHARED) virtual address space,
and Base / Adapter A / Adapter B are switched purely via Linux MMU mmap(MAP_FIXED | MAP_SHARED)!
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Dict, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pte_module import get_layer_linear, resolve_proj_path

BASE_DIR = Path(__file__).resolve().parent


def ensure_libpte_mmu(so_path: Optional[Path] = None) -> Path:
    """Ensure libpte_mmu.so is compiled from libpte_mmu.c and return its path."""
    target = Path(so_path) if so_path is not None else (BASE_DIR / "libpte_mmu.so")
    src = BASE_DIR / "libpte_mmu.c"
    if not target.exists() or target.stat().st_mtime < src.stat().st_mtime:
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["gcc", "-O3", "-shared", "-fPIC", str(src), "-o", str(target)],
            check=True,
            capture_output=True,
            text=True,
        )
    return target


def load_adapter_layout(pte_path: Path) -> Dict:
    """Load layer indices, projection path, and tensor geometry from <adapter>.pte.json."""
    pte_path = Path(pte_path)
    meta_path = pte_path.with_suffix(".pte.json")
    meta = json.loads(meta_path.read_text())
    proj = resolve_proj_path(meta.get("proj", "mlp.gate_proj"))
    in_features = int(meta.get("in_features", meta["hidden_size"]))
    out_features = int(meta.get("out_features", meta["intermediate_size"]))
    layer_bytes = int(meta.get("layer_bytes", out_features * in_features * 2))
    return {
        "proj": proj,
        "layer_indices": [int(x) for x in meta["layer_indices"]],
        "in_features": in_features,
        "out_features": out_features,
        "pages_per_layer": int(meta["pages_per_layer"]),
        "layer_bytes": layer_bytes,
    }


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def read_smaps_summary() -> dict:
    out = {}
    for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
        for k in ("Rss", "Pss", "Shared_Clean", "Private_Clean", "Private_Dirty", "Anonymous"):
            if line.startswith(k + ":"):
                out[k] = int(line.split()[1])
    return out


def extract_backing_from_model(model, layers, proj: str, out_path: Path) -> None:
    """Write contiguous 4-KiB-aligned raw BF16 weight bytes for the selected layers to read-only backing file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.chmod(0o644)
    with open(out_path, "wb") as f:
        for layer_idx in layers:
            w = get_layer_linear(model, layer_idx, proj).weight.detach().cpu().contiguous()
            raw = w.view(torch.uint8).numpy().tobytes()
            assert len(raw) % 4096 == 0, f"Layer {layer_idx} {proj} not 4-KiB aligned ({len(raw)} bytes)"
            f.write(raw)
    out_path.chmod(0o444)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="Qwen/Qwen3-8B")
    ap.add_argument("--backing", default=str(BASE_DIR / "backing" / "pte_backing.bin"))
    ap.add_argument("--adapter_a", default=str(BASE_DIR / "adapters" / "adapter_sql_json.pte"))
    ap.add_argument("--adapter_b", default=str(BASE_DIR / "adapters" / "adapter_style_math.pte"))
    ap.add_argument("--out_json", default=str(BASE_DIR / "live_mmu_generation.json"))
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--auto_extract", action="store_true", help="Extract backing file directly from loaded model if missing")
    ap.add_argument("--local_files_only", action="store_true", help="Require locally cached HuggingFace files")
    args = ap.parse_args()

    layout = load_adapter_layout(Path(args.adapter_a))
    layers = layout["layer_indices"]
    proj = layout["proj"]
    in_features = layout["in_features"]
    out_features = layout["out_features"]
    layer_bytes = layout["layer_bytes"]

    torch.set_num_threads(args.threads)
    print(f"Loading {args.model_path} BF16 on CPU (proj={proj}, layers={layers})...", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=args.local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        local_files_only=args.local_files_only,
    )
    model.eval()
    print(f"Loaded on CPU in {time.time()-t0:.1f}s", flush=True)

    backing_path = Path(args.backing)
    if args.auto_extract and not backing_path.exists():
        print(f"Extracting read-only backing file -> {backing_path}", flush=True)
        extract_backing_from_model(model, layers, proj, backing_path)

    sha_before = file_sha256(backing_path)
    print(f"Backing file SHA-256 before: {sha_before}", flush=True)

    lib_path = ensure_libpte_mmu()
    lib = ctypes.CDLL(str(lib_path))
    lib.pte_open_ro.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.pte_open_ro.restype = ctypes.c_int
    lib.pte_mmap_base.argtypes = [ctypes.c_int, ctypes.c_size_t]
    lib.pte_mmap_base.restype = ctypes.c_void_p
    lib.pte_reset_base.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    lib.pte_reset_base.restype = ctypes.c_int
    lib.pte_apply_file.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_char_p]
    lib.pte_apply_file.restype = ctypes.c_int
    lib.pte_munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.pte_close.argtypes = [ctypes.c_int]

    sz = ctypes.c_size_t(0)
    fd = lib.pte_open_ro(str(backing_path).encode(), ctypes.byref(sz))
    assert fd >= 0 and sz.value == len(layers) * layer_bytes, (
        f"Backing file size {sz.value} != expected {len(layers) * layer_bytes}"
    )
    va = lib.pte_mmap_base(fd, sz.value)
    assert va is not None

    PyMemoryView_FromMemory = ctypes.pythonapi.PyMemoryView_FromMemory
    PyMemoryView_FromMemory.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int]
    PyMemoryView_FromMemory.restype = ctypes.py_object
    keep_mvs = []
    for slot, layer_idx in enumerate(layers):
        layer_va = va + slot * layer_bytes
        mv = PyMemoryView_FromMemory(layer_va, layer_bytes, 0x100)  # PyBUF_READ
        keep_mvs.append(mv)
        w_view = torch.frombuffer(mv, dtype=torch.bfloat16).view(out_features, in_features)
        assert w_view.data_ptr() == layer_va, "Not zero-copy!"
        target_lin = get_layer_linear(model, layer_idx, proj)
        assert torch.equal(target_lin.weight.data, w_view), f"Mismatch on layer {layer_idx} {proj}!"
        target_lin.weight = torch.nn.Parameter(w_view, requires_grad=False)
    print(f"All {len(layers)} {proj} layers bound ZERO-COPY to Linux read-only mmap VA!", flush=True)

    prompts = [
        {
            "id": "sql_unseen",
            "prompt": "Task: Find average total_due grouped by plan in invoices, returning the top 15.\nResponse:\n",
        },
        {
            "id": "math_unseen",
            "prompt": "Task: Calculate the total cost of 7 licenses at $120 each plus 10% tax.\nResponse:\n",
        },
        {
            "id": "shared_neutral",
            "prompt": "Task: Compute total weight_kg per carrier in shipments for hub = AMS.\nResponse:\n",
        },
    ]

    @torch.no_grad()
    def run_gen(tag: str):
        outputs = {}
        first_logits = None
        for item in prompts:
            p_ids = tokenizer.encode(item["prompt"], add_special_tokens=False)
            inp = torch.tensor([p_ids], dtype=torch.long)
            if first_logits is None:
                first_logits = model(input_ids=inp, use_cache=False).logits[0, -1, :].float().clone()
            gen = model.generate(
                inp,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            txt = tokenizer.decode(gen[0, len(p_ids):], skip_special_tokens=True).strip()
            outputs[item["id"]] = txt
            print(f"[{tag} | {item['id']}] {txt[:200]}", flush=True)
        return outputs, first_logits

    out_base, logits_base = run_gen("BASE")

    t_sw = time.perf_counter()
    remaps_a = lib.pte_apply_file(va, fd, sz.value, args.adapter_a.encode())
    ms_a = (time.perf_counter() - t_sw) * 1000.0
    assert remaps_a > 0
    print(f"Attached Adapter A via Linux MMU ({remaps_a} 4-KiB page remaps) in {ms_a:.3f} ms", flush=True)
    out_a, logits_a = run_gen("ADAPTER_A")

    t_sw = time.perf_counter()
    remaps_b = lib.pte_apply_file(va, fd, sz.value, args.adapter_b.encode())
    ms_b = (time.perf_counter() - t_sw) * 1000.0
    assert remaps_b > 0
    print(f"Hot-switched to Adapter B via Linux MMU ({remaps_b} 4-KiB page remaps) in {ms_b:.3f} ms", flush=True)
    out_b, logits_b = run_gen("ADAPTER_B")

    t_sw = time.perf_counter()
    rc = lib.pte_reset_base(va, fd, sz.value)
    ms_reset = (time.perf_counter() - t_sw) * 1000.0
    assert rc == 0
    p0 = tokenizer.encode(prompts[0]["prompt"], add_special_tokens=False)
    with torch.no_grad():
        logits_restored = model(input_ids=torch.tensor([p0]), use_cache=False).logits[0, -1, :].float()
    max_restore_diff = float((logits_base - logits_restored).abs().max().item())
    diff_a_vs_base = float((logits_base - logits_a).abs().max().item())
    diff_b_vs_base = float((logits_base - logits_b).abs().max().item())
    print(
        f"Restored Base in {ms_reset:.3f} ms | max_abs_diff(Base, Restored) = {max_restore_diff} | "
        f"max_diff(A,Base)={diff_a_vs_base:.4f} | max_diff(B,Base)={diff_b_vs_base:.4f}",
        flush=True,
    )
    assert max_restore_diff == 0.0, "Restored Base logits did not match bitwise!"

    smaps = read_smaps_summary()
    sha_after = file_sha256(backing_path)
    assert sha_before == sha_after, "Backing file SHA-256 changed!"

    res = {
        "model_path": args.model_path,
        "proj": proj,
        "backing_file": str(backing_path),
        "backing_bytes": sz.value,
        "sha256_before": sha_before,
        "sha256_after": sha_after,
        "sha256_unchanged": (sha_before == sha_after),
        "layers_mmu_mapped": layers,
        "adapter_a": {"path": args.adapter_a, "mmu_page_remaps": remaps_a, "attach_ms": round(ms_a, 3)},
        "adapter_b": {"path": args.adapter_b, "mmu_page_remaps": remaps_b, "hot_switch_ms": round(ms_b, 3)},
        "restore_base_ms": round(ms_reset, 3),
        "logit_verification": {
            "max_abs_diff_base_vs_restored": max_restore_diff,
            "max_abs_diff_adapter_a_vs_base": round(diff_a_vs_base, 5),
            "max_abs_diff_adapter_b_vs_base": round(diff_b_vs_base, 5),
        },
        "smaps_rollup_kb": smaps,
        "prompts": prompts,
        "generations": {
            "base": out_base,
            "adapter_a": out_a,
            "adapter_b": out_b,
        },
    }
    Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved live MMU generation proof to {args.out_json}", flush=True)

    for layer_idx in layers:
        get_layer_linear(model, layer_idx, proj).weight = torch.nn.Parameter(torch.empty(0), requires_grad=False)
    del keep_mvs
    lib.pte_munmap(va, sz.value)
    lib.pte_close(fd)


if __name__ == "__main__":
    main()

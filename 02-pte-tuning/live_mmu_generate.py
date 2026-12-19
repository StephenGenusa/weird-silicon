#!/usr/bin/env python3
"""End-to-end live LLM text generation on Linux where adapted linear layers
(single or multi-projection, e.g. gate_proj + down_proj) are backed ZERO-COPY
by a single read-only Linux mmap(PROT_READ, MAP_SHARED) virtual address space,
and Base / Adapter A / Adapter B are switched purely via Linux MMU mmap(MAP_FIXED | MAP_SHARED)!
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pte_module import PAGE_BYTES, get_layer_linear, resolve_proj_path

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
    """Load canonical slot layout and tensor geometry from <adapter>.pte.json.

    Supports both multi-projection ('slots') and legacy single-projection .pte.json files.
    """
    pte_path = Path(pte_path)
    meta_path = pte_path.with_suffix(".pte.json")
    meta = json.loads(meta_path.read_text())
    layer_indices = [int(x) for x in meta["layer_indices"]]
    if "slots" in meta:
        slots = [
            {
                "layer_idx": int(sl["layer_idx"]),
                "proj": resolve_proj_path(sl["proj"]),
                "in_features": int(sl["in_features"]),
                "out_features": int(sl["out_features"]),
                "pages": int(sl["pages"]),
                "page_offset": int(sl["page_offset"]),
                "bytes": int(sl["bytes"]),
            }
            for sl in meta["slots"]
        ]
        proj = meta.get("proj", ",".join(dict.fromkeys(sl["proj"] for sl in slots)))
        in_features = slots[0]["in_features"]
        out_features = slots[0]["out_features"]
        pages_per_layer = slots[0]["pages"]
        layer_bytes = slots[0]["bytes"]
    else:
        proj = resolve_proj_path(meta.get("proj", "mlp.gate_proj"))
        in_features = int(meta.get("in_features", meta["hidden_size"]))
        out_features = int(meta.get("out_features", meta["intermediate_size"]))
        pages_per_layer = int(meta["pages_per_layer"])
        layer_bytes = int(meta.get("layer_bytes", out_features * in_features * 2))
        slots = [
            {
                "layer_idx": l_idx,
                "proj": proj,
                "in_features": in_features,
                "out_features": out_features,
                "pages": pages_per_layer,
                "page_offset": i * pages_per_layer,
                "bytes": layer_bytes,
            }
            for i, l_idx in enumerate(layer_indices)
        ]

    total_bytes = sum(sl["bytes"] for sl in slots)
    return {
        "proj": proj,
        "projs": list(dict.fromkeys(sl["proj"] for sl in slots)),
        "layer_indices": layer_indices,
        "in_features": in_features,
        "out_features": out_features,
        "pages_per_layer": pages_per_layer,
        "layer_bytes": layer_bytes,
        "slots": slots,
        "total_bytes": total_bytes,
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


def extract_backing_from_model(model, slots: List[Dict], out_path: Path) -> None:
    """Write contiguous 4-KiB-aligned raw BF16 weight bytes for all adapter slots to a read-only file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.chmod(0o644)
    with open(out_path, "wb") as f:
        for sl in slots:
            w = get_layer_linear(model, sl["layer_idx"], sl["proj"]).weight.detach().cpu().contiguous()
            raw = w.view(torch.uint8).numpy().tobytes()
            if len(raw) != sl["bytes"] or len(raw) % PAGE_BYTES != 0:
                raise ValueError(
                    f"Slot layer={sl['layer_idx']} proj={sl['proj']} byte size {len(raw)} "
                    f"!= expected {sl['bytes']} (4-KiB aligned)"
                )
            f.write(raw)
    out_path.chmod(0o444)


def bind_slots_zero_copy(model, va: int, slots: List[Dict]) -> List:
    """Bind every (layer_idx, proj) weight tensor zero-copy to its read-only mmap VA slot."""
    PyMemoryView_FromMemory = ctypes.pythonapi.PyMemoryView_FromMemory
    PyMemoryView_FromMemory.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int]
    PyMemoryView_FromMemory.restype = ctypes.py_object
    keep_mvs = []
    for sl in slots:
        slot_va = va + int(sl["page_offset"]) * PAGE_BYTES
        mv = PyMemoryView_FromMemory(slot_va, int(sl["bytes"]), 0x100)  # PyBUF_READ
        keep_mvs.append(mv)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given buffer is not writable")
            w_view = torch.frombuffer(mv, dtype=torch.bfloat16).view(
                int(sl["out_features"]), int(sl["in_features"])
            )
        assert w_view.data_ptr() == slot_va, "Not zero-copy!"
        target_lin = get_layer_linear(model, int(sl["layer_idx"]), sl["proj"])
        assert torch.equal(target_lin.weight.data, w_view), (
            f"Mismatch on layer {sl['layer_idx']} {sl['proj']}!"
        )
        target_lin.weight = torch.nn.Parameter(w_view, requires_grad=False)
    return keep_mvs


def unbind_slots(model, slots: List[Dict]) -> None:
    """Release zero-copy tensor views before munmap."""
    for sl in slots:
        get_layer_linear(model, int(sl["layer_idx"]), sl["proj"]).weight = torch.nn.Parameter(
            torch.empty(0), requires_grad=False
        )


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
    slots = layout["slots"]
    total_bytes = layout["total_bytes"]
    layers = layout["layer_indices"]
    proj = layout["proj"]

    torch.set_num_threads(args.threads)
    print(f"Loading {args.model_path} BF16 on CPU (proj={proj}, slots={len(slots)}, layers={layers})...", flush=True)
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
        print(f"Extracting read-only backing file ({total_bytes:,} B) -> {backing_path}", flush=True)
        extract_backing_from_model(model, slots, backing_path)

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
    assert fd >= 0 and sz.value == total_bytes, (
        f"Backing file size {sz.value} != expected {total_bytes}"
    )
    va = lib.pte_mmap_base(fd, sz.value)
    assert va is not None

    keep_mvs = bind_slots_zero_copy(model, va, slots)
    print(f"All {len(slots)} slots ({proj}) bound ZERO-COPY to Linux read-only mmap VA!", flush=True)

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

    try:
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
            "slots": slots,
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
    finally:
        unbind_slots(model, slots)
        del keep_mvs
        lib.pte_munmap(va, sz.value)
        lib.pte_close(fd)


if __name__ == "__main__":
    main()

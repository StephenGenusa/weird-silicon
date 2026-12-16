#!/usr/bin/env python3
"""End-to-end live Qwen3-8B text generation on AMD EPYC where all 8 adapted gate_proj layers
are backed ZERO-COPY by a single read-only Linux mmap(PROT_READ, MAP_SHARED) virtual address space,
and Base / Adapter A / Adapter B are switched purely via Linux MMU mmap(MAP_FIXED | MAP_SHARED)!
"""
import argparse
import ctypes
import hashlib
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
LIB_PATH = str(BASE_DIR / "libpte_mmu.so")
LAYER_BYTES = 12288 * 4096 * 2  # 100,663,296 bytes = 96 MiB = 24,576 4-KiB pages
LAYERS = [12, 15, 18, 21, 24, 27, 30, 33]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="Qwen/Qwen3-8B")
    ap.add_argument("--backing", default=str(BASE_DIR / "backing" / "qwen3_8b_wg_8layers.bin"))
    ap.add_argument("--adapter_a", default=str(BASE_DIR / "adapters" / "adapter_sql_json.pte"))
    ap.add_argument("--adapter_b", default=str(BASE_DIR / "adapters" / "adapter_style_math.pte"))
    ap.add_argument("--out_json", default=str(BASE_DIR / "live_mmu_generation.json"))
    ap.add_argument("--max_new_tokens", type=int, default=64)
    args = ap.parse_args()

    backing_path = Path(args.backing)
    sha_before = file_sha256(backing_path)
    print(f"Backing file SHA-256 before: {sha_before}", flush=True)

    # Load native Linux MMU helper
    lib = ctypes.CDLL(LIB_PATH)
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
    assert fd >= 0 and sz.value == len(LAYERS) * LAYER_BYTES
    va = lib.pte_mmap_base(fd, sz.value)
    assert va is not None

    torch.set_num_threads(32)
    print("Loading Qwen3-8B BF16 on EPYC CPU...", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map="cpu",
        local_files_only=True,
    )
    model.eval()
    print(f"Loaded on CPU in {time.time()-t0:.1f}s", flush=True)

    # Bind all 8 gate_proj.weight tensors ZERO-COPY to the read-only mmap VA!
    PyMemoryView_FromMemory = ctypes.pythonapi.PyMemoryView_FromMemory
    PyMemoryView_FromMemory.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int]
    PyMemoryView_FromMemory.restype = ctypes.py_object
    keep_mvs = []
    for slot, layer_idx in enumerate(LAYERS):
        layer_va = va + slot * LAYER_BYTES
        mv = PyMemoryView_FromMemory(layer_va, LAYER_BYTES, 0x100)  # PyBUF_READ
        keep_mvs.append(mv)
        w_view = torch.frombuffer(mv, dtype=torch.bfloat16).view(12288, 4096)
        assert w_view.data_ptr() == layer_va, "Not zero-copy!"
        # Verify bitwise equality with original safetensors weight before replacing reference
        orig_w = model.model.layers[layer_idx].mlp.gate_proj.weight.data
        assert torch.equal(orig_w, w_view), f"Mismatch on layer {layer_idx}!"
        model.model.layers[layer_idx].mlp.gate_proj.weight = torch.nn.Parameter(w_view, requires_grad=False)
    print("All 8 gate_proj layers bound ZERO-COPY to Linux read-only mmap VA!", flush=True)

    # Prompts: 1 SQL-domain (unseen schema), 1 Math-domain (unseen noun), 1 shared neutral prompt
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

    # 1) Base
    out_base, logits_base = run_gen("BASE")

    # 2) Attach Adapter A via Linux MMU MAP_FIXED
    t_sw = time.perf_counter()
    remaps_a = lib.pte_apply_file(va, fd, sz.value, args.adapter_a.encode())
    ms_a = (time.perf_counter() - t_sw) * 1000.0
    assert remaps_a > 0
    print(f"Attached Adapter A via Linux MMU ({remaps_a} 4-KiB page remaps) in {ms_a:.3f} ms", flush=True)
    out_a, logits_a = run_gen("ADAPTER_A_SQL")

    # 3) Hot-switch to Adapter B via Linux MMU MAP_FIXED
    t_sw = time.perf_counter()
    remaps_b = lib.pte_apply_file(va, fd, sz.value, args.adapter_b.encode())
    ms_b = (time.perf_counter() - t_sw) * 1000.0
    assert remaps_b > 0
    print(f"Hot-switched to Adapter B via Linux MMU ({remaps_b} 4-KiB page remaps) in {ms_b:.3f} ms", flush=True)
    out_b, logits_b = run_gen("ADAPTER_B_MATH")

    # 4) Restore Base in ONE mmap call & verify BIT-EXACT logit restoration!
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
    print(f"Restored Base in {ms_reset:.3f} ms | max_abs_diff(Base, Restored) = {max_restore_diff} | "
          f"max_diff(A,Base)={diff_a_vs_base:.4f} | max_diff(B,Base)={diff_b_vs_base:.4f}", flush=True)
    assert max_restore_diff == 0.0, "Restored Base logits did not match bitwise!"

    smaps = read_smaps_summary()
    sha_after = file_sha256(backing_path)
    assert sha_before == sha_after, "Backing file SHA-256 changed!"

    res = {
        "backing_file": str(backing_path),
        "backing_bytes": sz.value,
        "sha256_before": sha_before,
        "sha256_after": sha_after,
        "sha256_unchanged": (sha_before == sha_after),
        "layers_mmu_mapped": LAYERS,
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
            "adapter_a_sql": out_a,
            "adapter_b_math": out_b,
        },
    }
    Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved live MMU generation proof to {args.out_json}", flush=True)

    # Clean teardown before munmap
    for layer_idx in LAYERS:
        model.model.layers[layer_idx].mlp.gate_proj.weight = torch.nn.Parameter(torch.empty(0), requires_grad=False)
    del keep_mvs
    lib.pte_munmap(va, sz.value)
    lib.pte_close(fd)


if __name__ == "__main__":
    main()

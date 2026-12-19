#!/usr/bin/env python3
"""Extract untouched BF16 linear weights from any safetensors model directory into a 4-KiB-aligned read-only backing file."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List

import torch
from safetensors import safe_open

from live_mmu_generate import load_adapter_layout
from pte_module import PAGE_BYTES, resolve_proj_path

BASE_DIR = Path(__file__).resolve().parent


def extract_from_safetensors_dir(model_dir: Path, slots: List[Dict], out_path: Path) -> Dict:
    """Extract contiguous 4-KiB-aligned raw tensor bytes for `slots` from a local safetensors directory."""
    model_dir = Path(model_dir)
    index_path = model_dir / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text())["weight_map"] if index_path.exists() else None

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.chmod(0o644)

    h_all = hashlib.sha256()
    slot_hashes: List[Dict] = []
    total_bytes = 0

    with open(out_path, "wb") as f_out:
        for sl in slots:
            layer_idx = int(sl["layer_idx"])
            proj_path = resolve_proj_path(sl["proj"])
            key = f"model.layers.{layer_idx}.{proj_path}.weight"
            shard_name = weight_map[key] if weight_map is not None else "model.safetensors"
            shard = model_dir / shard_name
            with safe_open(str(shard), framework="pt", device="cpu") as sf:
                t = sf.get_tensor(key).contiguous()
            raw = t.view(torch.uint8).numpy().tobytes()
            if len(raw) % PAGE_BYTES != 0:
                raise ValueError(f"Tensor {key} is not 4-KiB aligned ({len(raw)} bytes)")
            if "bytes" in sl and len(raw) != int(sl["bytes"]):
                raise ValueError(f"Tensor {key} byte size {len(raw)} != expected {sl['bytes']}")
            sh = hashlib.sha256(raw).hexdigest()
            f_out.write(raw)
            h_all.update(raw)
            total_bytes += len(raw)
            slot_hashes.append({
                "layer_idx": layer_idx,
                "proj": proj_path,
                "shape": list(t.shape),
                "bytes": len(raw),
                "sha256": sh,
            })

    os.chmod(out_path, 0o444)
    return {
        "backing_file": str(out_path),
        "total_bytes": total_bytes,
        "sha256": h_all.hexdigest(),
        "slots": slot_hashes,
    }


def main():
    ap = argparse.ArgumentParser(description="Extract 4-KiB-aligned read-only backing file from safetensors")
    ap.add_argument("--model_dir", type=Path, default=Path(os.environ.get("QWEN3_8B_DIR", "./models/Qwen3-8B")))
    ap.add_argument("--adapter_pte", type=Path, default=None, help="Optional .pte adapter whose .pte.json defines exact slots")
    ap.add_argument("--layers", type=str, default="12,15,18,21,24,27,30,33")
    ap.add_argument("--proj", type=str, default="mlp.gate_proj")
    ap.add_argument("--out_file", type=Path, default=BASE_DIR / "backing" / "pte_backing.bin")
    ap.add_argument("--meta_json", type=Path, default=BASE_DIR / "backing_meta.json")
    args = ap.parse_args()

    if args.adapter_pte is not None:
        layout = load_adapter_layout(args.adapter_pte)
        slots = layout["slots"]
    else:
        projs = [resolve_proj_path(p.strip()) for p in args.proj.split(",") if p.strip()]
        layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
        slots = [{"layer_idx": l, "proj": pp} for pp in projs for l in layers]

    meta = extract_from_safetensors_dir(args.model_dir, slots, args.out_file)
    args.meta_json.parent.mkdir(parents=True, exist_ok=True)
    args.meta_json.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Extracted {len(slots)} slots ({meta['total_bytes']:,} bytes, sha256={meta['sha256'][:16]}...) -> {args.out_file}")


if __name__ == "__main__":
    main()

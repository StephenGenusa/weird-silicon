#!/usr/bin/env python3
"""Extract untouched BF16 gate_proj.weight tensors from Qwen3-8B safetensors into page-aligned read-only backing files."""
import hashlib
import json
import os
from pathlib import Path
from safetensors import safe_open
import torch

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("QWEN3_8B_DIR", "./models/Qwen3-8B"))
SCRATCH_DIR = Path(os.environ.get("PTE_BACKING_DIR", str(BASE_DIR / "backing")))
SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
LAYERS = [12, 15, 18, 21, 24, 27, 30, 33]


def main():
    weight_map = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    out_8 = SCRATCH_DIR / "qwen3_8b_wg_8layers.bin"
    out_1 = SCRATCH_DIR / "qwen3_8b_wg_layer12.bin"

    h8 = hashlib.sha256()
    layer_hashes = {}

    with open(out_8, "wb") as f8:
        for slot, idx in enumerate(LAYERS):
            key = f"model.layers.{idx}.mlp.gate_proj.weight"
            shard = MODEL_DIR / weight_map[key]
            with safe_open(str(shard), framework="pt", device="cpu") as sf:
                t = sf.get_tensor(key).contiguous()
            assert t.dtype == torch.bfloat16 and tuple(t.shape) == (12288, 4096)
            raw = t.view(torch.uint8).numpy().tobytes()
            assert len(raw) == 12288 * 4096 * 2 == 100663296
            assert len(raw) % 4096 == 0
            lh = hashlib.sha256(raw).hexdigest()
            layer_hashes[str(idx)] = lh
            f8.write(raw)
            h8.update(raw)
            if slot == 0:
                out_1.write_bytes(raw)
            print(f"Slot {slot} (layer {idx}): {len(raw)} bytes, sha256={lh[:16]}...")

    # Make both backing files read-only (0444) to enforce immutability at OS level too!
    os.chmod(out_8, 0o444)
    os.chmod(out_1, 0o444)

    meta = {
        "layers": LAYERS,
        "backing_8layers": str(out_8),
        "backing_8layers_bytes": out_8.stat().st_size,
        "backing_8layers_sha256": h8.hexdigest(),
        "backing_layer12": str(out_1),
        "backing_layer12_bytes": out_1.stat().st_size,
        "backing_layer12_sha256": layer_hashes[str(LAYERS[0])],
        "layer_sha256": layer_hashes,
    }
    meta_path = BASE_DIR / "backing_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print("Done! Saved backing_meta.json")


if __name__ == "__main__":
    main()

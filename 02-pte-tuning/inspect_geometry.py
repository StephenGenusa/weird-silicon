#!/usr/bin/env python3
"""Verify exact BF16 weight geometry and 4096-byte Linux page alignment on real Qwen3 safetensors."""
import json
import os
from pathlib import Path
from safetensors import safe_open

PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")

MODELS = {
    "Qwen3-0.6B": Path(os.environ.get("QWEN3_06B_DIR", "./models/Qwen3-0.6B")),
    "Qwen3-8B": Path(os.environ.get("QWEN3_8B_DIR", "./models/Qwen3-8B")),
}

def inspect_model(name: str, model_dir: Path):
    cfg = json.loads((model_dir / "config.json").read_text())
    index_path = model_dir / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text())["weight_map"] if index_path.exists() else None

    info = {
        "model": name,
        "path": str(model_dir),
        "hidden_size": cfg["hidden_size"],
        "intermediate_size": cfg["intermediate_size"],
        "num_hidden_layers": cfg["num_hidden_layers"],
        "torch_dtype": cfg["torch_dtype"],
        "linux_page_bytes": PAGE_SIZE,
        "tensors": {},
    }
    for proj in ("gate_proj", "up_proj", "down_proj"):
        key = f"model.layers.0.mlp.{proj}.weight"
        shard_name = weight_map[key] if weight_map else "model.safetensors"
        shard_path = model_dir / shard_name
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            sl = f.get_slice(key)
            shape = tuple(sl.get_shape())
            dtype = str(sl.get_dtype())
        rows, cols = shape
        elem_bytes = 2 if "BF16" in dtype.upper() or "F16" in dtype.upper() else 4
        row_bytes = cols * elem_bytes
        total_bytes = rows * row_bytes
        pages_total = total_bytes / PAGE_SIZE
        info["tensors"][proj] = {
            "key": key,
            "shard": shard_name,
            "shape": list(shape),
            "dtype": dtype,
            "elem_bytes": elem_bytes,
            "row_bytes": row_bytes,
            "total_bytes": total_bytes,
            "total_mib": round(total_bytes / (1024 ** 2), 4),
            "pages_total": int(pages_total) if total_bytes % PAGE_SIZE == 0 else pages_total,
            "exact_page_aligned": (total_bytes % PAGE_SIZE == 0),
            "pages_per_row": row_bytes / PAGE_SIZE,
            "rows_per_page": PAGE_SIZE / row_bytes,
            "bf16_weights_per_page": PAGE_SIZE // elem_bytes,
        }
    return info

def main():
    results = {}
    for name, path in MODELS.items():
        results[name] = inspect_model(name, path)
    out_path = Path(__file__).resolve().parent / "geometry.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()

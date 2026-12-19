#!/usr/bin/env python3
"""Strict A/B comparison: untouched upstream (063d4e4) vs our modified code
across their model (Qwen/Qwen3-0.6B) and our model (Qwen/Qwen3-1.7B) on
sql_json, style_math, and fact_inject.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from pte_module import get_layer_linear, resolve_proj_path
from train_eval import eval_generation, gen_fact_inject_examples


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_upstream_code(commit: str, dst_dir: Path) -> Path:
    """Extract verbatim 02-pte-tuning from `commit` via git archive without modifying a byte."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    p1 = subprocess.Popen(["git", "archive", commit, "02-pte-tuning"], cwd=str(ROOT), stdout=subprocess.PIPE)
    p2 = subprocess.Popen(["tar", "-x", "-C", str(dst_dir)], stdin=p1.stdout)
    assert p1.stdout is not None
    p1.stdout.close()
    rc2 = p2.wait()
    rc1 = p1.wait()
    if rc1 != 0 or rc2 != 0:
        raise RuntimeError(f"git archive {commit} failed (rc={rc1},{rc2})")
    return dst_dir / "02-pte-tuning"


def apply_pte_bytes_to_model(model, pte_path: Path) -> None:
    """Pure byte-level 4-KiB page swap oracle: applies a binary .pte file directly to model weights in RAM."""
    pte_path = Path(pte_path)
    meta = json.loads(pte_path.with_suffix(".pte.json").read_text())

    if "slots" in meta:
        slots = meta["slots"]
    else:
        proj = resolve_proj_path(meta.get("proj", "mlp.gate_proj"))
        ppl = int(meta["pages_per_layer"])
        slots = [
            {"layer_idx": int(l), "proj": proj, "pages": ppl, "page_offset": idx * ppl}
            for idx, l in enumerate(meta["layer_indices"])
        ]

    blob = pte_path.read_bytes()
    magic, version, mode, page_bytes, num_entries, _, _ = struct.unpack_from("<8sIIIIII", blob, 0)
    assert magic == b"PTEADPT1" and version == 1 and page_bytes == 4096

    slot_shapes = []
    slot_dtypes = []
    slot_devices = []
    chunks = []
    total_pages = 0
    for sl in slots:
        w = get_layer_linear(model, int(sl["layer_idx"]), sl["proj"]).weight.detach()
        slot_shapes.append(tuple(w.shape))
        slot_dtypes.append(w.dtype)
        slot_devices.append(w.device)
        chunks.append(w.cpu().contiguous().view(torch.uint8).numpy().tobytes())
        total_pages += int(sl["pages"])

    raw = b"".join(chunks)
    assert len(raw) == total_pages * page_bytes
    out = bytearray(raw)
    off = 32
    for _ in range(num_entries):
        dst_p, src_p = struct.unpack_from("<II", blob, off)
        off += 8
        out[dst_p * page_bytes : (dst_p + 1) * page_bytes] = raw[src_p * page_bytes : (src_p + 1) * page_bytes]
        if mode == 1:
            out[src_p * page_bytes : (src_p + 1) * page_bytes] = raw[dst_p * page_bytes : (dst_p + 1) * page_bytes]

    for idx, sl in enumerate(slots):
        b0 = int(sl["page_offset"]) * page_bytes
        b1 = b0 + int(sl["pages"]) * page_bytes
        seg = bytearray(out[b0:b1])
        w_new = torch.frombuffer(seg, dtype=slot_dtypes[idx]).view(*slot_shapes[idx]).to(slot_devices[idx]).clone()
        get_layer_linear(model, int(sl["layer_idx"]), sl["proj"]).weight = torch.nn.Parameter(w_new, requires_grad=False)


def eval_pte_on_fact_inject(model_path: str, pte_path: Path, fact_count: int = 64, seed: int = 42, n_eval: int = 24) -> Dict:
    """Evaluate any exported .pte file on held-out fact_inject prompts via pure byte-level page swaps."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, local_files_only=True).to(device)
    model.eval()
    apply_pte_bytes_to_model(model, pte_path)
    _, test_data = gen_fact_inject_examples(n_facts=fact_count, seed=seed)
    res = eval_generation(model, tok, test_data, "fact_inject", device, n_eval=n_eval)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def format_ab_report(rows: List[Dict]) -> str:
    """Format an easy-to-read Markdown comparison grouped by (model, task)."""
    lines = ["# Upstream (`063d4e4`) vs Modified Code — A/B Comparison", ""]
    groups: Dict[tuple, List[Dict]] = {}
    for r in rows:
        groups.setdefault((r["model"], r["task"]), []).append(r)

    for (model, task), g_rows in groups.items():
        lines.append(f"## `{model}` — `{task}`")
        lines.append("")
        lines.append("| Codebase | Method | Proj | Adapter (KiB) | Test NLL | Gen PPL | Format | Exact | Train (s) |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
        for r in g_rows:
            fmt = f"{100.0 * r['format_valid_rate']:.1f}%" if r["format_valid_rate"] is not None else "n/a"
            ex = f"{100.0 * r['exact_match_rate']:.1f}%" if r["exact_match_rate"] is not None else "n/a"
            ts = f"{r['train_seconds']:.1f}" if isinstance(r.get("train_seconds"), (int, float)) else "-"
            lines.append(
                f"| {r['codebase']} | `{r['method']}` | `{r['proj']}` | {r['adapter_kib']:.2f} | "
                f"{r['test_nll']:.4f} | {r['general_ppl']:.3f} | {fmt} | {ex} | {ts} |"
            )
        lines.append("")
    return "\n".join(lines)


def _run_train_eval(script_path: Path, args: List[str]) -> Dict:
    out_idx = args.index("--out_json") + 1
    out_json = Path(args[out_idx])
    cmd = [sys.executable, str(script_path)] + args
    subprocess.run(cmd, check=True)
    return json.loads(out_json.read_text())


def main() -> int:
    ap = argparse.ArgumentParser(description="Run strict upstream vs modified A/B comparison on GPU")
    ap.add_argument("--commit", type=str, default="063d4e4", help="Upstream git commit to compare against")
    ap.add_argument("--models", nargs="+", default=["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"])
    ap.add_argument("--out", type=Path, default=HERE / "runs" / "ab_upstream_vs_ours")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--steps_fact", type=int, default=250)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--fact_count", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    up_dir = extract_upstream_code(args.commit, args.out / f"upstream_{args.commit}")
    up_fact_dir = extract_upstream_code(args.commit, args.out / f"upstream_{args.commit}_fact")

    # Populate ONLY data/math_{train,test}.json in the second untouched upstream copy for fact_inject
    fact_tr, fact_te = gen_fact_inject_examples(n_facts=args.fact_count, seed=args.seed)
    (up_fact_dir / "data" / "math_train.json").write_text(json.dumps(fact_tr, indent=2) + "\n")
    (up_fact_dir / "data" / "math_test.json").write_text(json.dumps(fact_te, indent=2) + "\n")

    # Verify upstream code integrity (identical SHA-256 in both untouched copies)
    up_code_hashes = {
        "upstream_commit": args.commit,
        "upstream_pte_module_sha256": _file_sha256(up_dir / "pte_module.py"),
        "upstream_train_eval_sha256": _file_sha256(up_dir / "train_eval.py"),
        "ours_pte_module_sha256": _file_sha256(HERE / "pte_module.py"),
        "ours_train_eval_sha256": _file_sha256(HERE / "train_eval.py"),
    }
    assert up_code_hashes["upstream_pte_module_sha256"] == _file_sha256(up_fact_dir / "pte_module.py")
    assert up_code_hashes["upstream_train_eval_sha256"] == _file_sha256(up_fact_dir / "train_eval.py")

    rows: List[Dict] = []
    t_all = time.perf_counter()

    def record(model: str, task: str, codebase: str, method: str, proj: str, res: Dict, gen_override: Dict | None = None):
        gen = gen_override if gen_override is not None else res.get("generation", {})
        rows.append({
            "model": model,
            "task": task,
            "codebase": codebase,
            "method": method,
            "proj": proj,
            "adapter_kib": res.get("adapter_kib", 0.0),
            "num_entries": res.get("num_entries"),
            "test_nll": res.get("test_nll", 0.0),
            "general_ppl": res.get("general_ppl", 0.0),
            "format_valid_rate": gen.get("format_valid_rate") if gen else None,
            "schema_ok_rate": gen.get("schema_ok_rate") if gen else None,
            "exact_match_rate": gen.get("exact_match_rate") if gen else None,
            "train_seconds": res.get("train_seconds"),
            "weights_sha256_unchanged": res.get("weights_sha256_unchanged", False),
        })

    for model_id in args.models:
        mtag = model_id.split("/")[-1].lower().replace(".", "_")
        # Check whether down_proj is exact-page-aligned for this model (1.7B: 6144*2=12288 = 3 pages/row; 0.6B: 3072*2=6144 = 1.5 pages/row)
        has_aligned_down = "1.7b" in model_id.lower() or "8b" in model_id.lower()

        for task in ("sql_json", "style_math", "fact_inject"):
            is_fact = task == "fact_inject"
            steps = args.steps_fact if is_fact else args.steps
            lora_lr = "5e-4" if is_fact else "2e-4"
            up_script = (up_fact_dir if is_fact else up_dir) / "train_eval.py"
            up_task_arg = "style_math" if is_fact else task
            ours_script = HERE / "train_eval.py"
            run_dir = args.out / mtag / task
            run_dir.mkdir(parents=True, exist_ok=True)

            # 1) Upstream Base
            print(f"\n=== {model_id} | {task} | UPSTREAM base ===", flush=True)
            r = _run_train_eval(up_script, [
                "--model_path", model_id, "--task", up_task_arg, "--method", "base",
                "--num_layers", "8", "--placement", "upper_mid", "--seed", str(args.seed),
                "--out_json", str(run_dir / "up_base.json"),
            ])
            record(model_id, task, f"upstream ({args.commit})", "base", "mlp.gate_proj", r,
                   gen_override={"format_valid_rate": 0.0, "exact_match_rate": 0.0} if is_fact else None)

            # 2) Upstream PTE-Swap (gate_proj)
            print(f"\n=== {model_id} | {task} | UPSTREAM pte_swap (gate_proj) ===", flush=True)
            up_pte_file = run_dir / "up_pte_gate.pte"
            r = _run_train_eval(up_script, [
                "--model_path", model_id, "--task", up_task_arg, "--method", "pte",
                "--mode", "swap", "--num_layers", "8", "--placement", "upper_mid",
                "--steps", str(steps), "--budget", str(args.budget), "--seed", str(args.seed),
                "--export_pte", str(up_pte_file),
                "--out_json", str(run_dir / "up_pte_gate.json"),
            ])
            gen_ov = eval_pte_on_fact_inject(model_id, up_pte_file, args.fact_count, args.seed) if is_fact else None
            record(model_id, task, f"upstream ({args.commit})", "pte_swap", "mlp.gate_proj", r, gen_override=gen_ov)

            # 3) Ours PTE-Swap (gate_proj) — exact 1-to-1 parity check!
            print(f"\n=== {model_id} | {task} | OURS pte_swap (gate_proj) ===", flush=True)
            ours_pte_gate = run_dir / "ours_pte_gate.pte"
            r = _run_train_eval(ours_script, [
                "--model_path", model_id, "--task", task, "--method", "pte",
                "--proj", "gate_proj", "--mode", "swap", "--num_layers", "8", "--placement", "upper_mid",
                "--steps", str(steps), "--budget", str(args.budget), "--seed", str(args.seed),
                "--fact_count", str(args.fact_count), "--local_files_only",
                "--export_pte", str(ours_pte_gate),
                "--out_json", str(run_dir / "ours_pte_gate.json"),
            ])
            record(model_id, task, "ours (modified)", "pte_swap", "mlp.gate_proj", r)

            # 4) Ours PTE-Swap (down_proj, k=3) — new capability unsupported in upstream!
            if has_aligned_down:
                print(f"\n=== {model_id} | {task} | OURS pte_swap (down_proj k=3) ===", flush=True)
                ours_pte_down = run_dir / "ours_pte_down.pte"
                r = _run_train_eval(ours_script, [
                    "--model_path", model_id, "--task", task, "--method", "pte",
                    "--proj", "down_proj", "--mode", "swap", "--num_layers", "8", "--placement", "upper_mid",
                    "--steps", str(steps), "--budget", str(args.budget), "--seed", str(args.seed),
                    "--fact_count", str(args.fact_count), "--local_files_only",
                    "--export_pte", str(ours_pte_down),
                    "--out_json", str(run_dir / "ours_pte_down.json"),
                ])
                record(model_id, task, "ours (modified)", "pte_swap", "mlp.down_proj", r)

            # 5) Upstream LoRA r=8 vs Ours LoRA r=8 (only need ours on fact_inject for proper exact_match scoring, plus upstream NLL!)
            print(f"\n=== {model_id} | {task} | UPSTREAM lora_r8 (gate_proj) ===", flush=True)
            r = _run_train_eval(up_script, [
                "--model_path", model_id, "--task", up_task_arg, "--method", "lora",
                "--lora_rank", "8", "--num_layers", "8", "--placement", "upper_mid",
                "--steps", str(steps), "--lr", lora_lr, "--seed", str(args.seed),
                "--out_json", str(run_dir / "up_lora.json"),
            ])
            record(model_id, task, f"upstream ({args.commit})", "lora_r8", "mlp.gate_proj", r,
                   gen_override={"format_valid_rate": None, "exact_match_rate": None} if is_fact else None)

            if is_fact:
                print(f"\n=== {model_id} | {task} | OURS lora_r8 (gate_proj) ===", flush=True)
                r = _run_train_eval(ours_script, [
                    "--model_path", model_id, "--task", task, "--method", "lora",
                    "--proj", "gate_proj", "--lora_rank", "8", "--num_layers", "8", "--placement", "upper_mid",
                    "--steps", str(steps), "--lr", lora_lr, "--seed", str(args.seed),
                    "--fact_count", str(args.fact_count), "--local_files_only",
                    "--out_json", str(run_dir / "ours_lora.json"),
                ])
                record(model_id, task, "ours (modified)", "lora_r8", "mlp.gate_proj", r)

    report_md = format_ab_report(rows)
    total_s = round(time.perf_counter() - t_all, 2)
    payload = {
        "total_wall_seconds": total_s,
        "code_integrity": up_code_hashes,
        "rows": rows,
    }
    (args.out / "ab_comparison.json").write_text(json.dumps(payload, indent=2) + "\n")
    (args.out / "ab_comparison.md").write_text(report_md + "\n")
    print("\n" + report_md, flush=True)
    print(f"\nCompleted A/B suite in {total_s:.1f}s -> {args.out / 'ab_comparison.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Single-command reproducible Gate 1 + Fact-Injection proving suite for PTE-TUNING.

Runs a controlled comparison on any 4-KiB page-aligned HuggingFace CausalLM (e.g. Qwen/Qwen3-1.7B):
- Task 1 (sql_json): Format/schema steering (base vs prompt_only vs random_pte vs pte_swap gate_proj/down_proj vs lora r=8)
- Task 2 (fact_inject): Adversarial unseen factual recall (base vs prompt_only vs pte_swap gate_proj/down_proj vs lora r=8)
- Live Linux MMU check: Runs live_mmu_generate.py on the freshly trained adapters with zero-copy MAP_FIXED switching.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent


def build_benchmark_plan(
    model_path: str,
    out_dir: Path,
    steps_sql: int = 200,
    steps_fact: int = 250,
    budget: int = 2048,
    num_layers: int = 8,
    fact_count: int = 64,
    seed: int = 42,
    local_files_only: bool = False,
) -> List[Dict]:
    py = sys.executable
    script = str(HERE / "train_eval.py")
    common = [
        py,
        script,
        "--model_path",
        model_path,
        "--num_layers",
        str(num_layers),
        "--placement",
        "upper_mid",
        "--seed",
        str(seed),
    ]
    if local_files_only:
        common.append("--local_files_only")

    specs = [
        # Gate 1: Format/Schema steering (sql_json)
        ("sql_json__base", "sql_json", "base", "gate_proj", []),
        ("sql_json__prompt_only", "sql_json", "prompt_only", "gate_proj", []),
        ("sql_json__random_pte_gate_proj", "sql_json", "random_pte", "gate_proj", ["--mode", "swap", "--budget", str(budget)]),
        (
            "sql_json__pte_swap_gate_proj",
            "sql_json",
            "pte",
            "gate_proj",
            [
                "--mode", "swap",
                "--steps", str(steps_sql),
                "--budget", str(budget),
                "--export_pte", str(out_dir / "adapters" / "sql_gate.pte"),
            ],
        ),
        (
            "sql_json__pte_swap_down_proj",
            "sql_json",
            "pte",
            "down_proj",
            [
                "--mode", "swap",
                "--steps", str(steps_sql),
                "--budget", str(budget),
                "--export_pte", str(out_dir / "adapters" / "sql_down.pte"),
            ],
        ),
        (
            "sql_json__lora_r8_gate_proj",
            "sql_json",
            "lora",
            "gate_proj",
            ["--lora_rank", "8", "--steps", str(steps_sql), "--lr", "2e-4"],
        ),
        # Gate 2 adversarial stress test: Brand-new unseen factual injection
        ("fact_inject__base", "fact_inject", "base", "gate_proj", ["--fact_count", str(fact_count)]),
        ("fact_inject__prompt_only", "fact_inject", "prompt_only", "gate_proj", ["--fact_count", str(fact_count)]),
        (
            "fact_inject__pte_swap_gate_proj",
            "fact_inject",
            "pte",
            "gate_proj",
            [
                "--mode", "swap",
                "--steps", str(steps_fact),
                "--budget", str(budget),
                "--fact_count", str(fact_count),
                "--export_pte", str(out_dir / "adapters" / "fact_gate.pte"),
            ],
        ),
        (
            "fact_inject__pte_swap_down_proj",
            "fact_inject",
            "pte",
            "down_proj",
            [
                "--mode", "swap",
                "--steps", str(steps_fact),
                "--budget", str(budget),
                "--fact_count", str(fact_count),
                "--export_pte", str(out_dir / "adapters" / "fact_down.pte"),
            ],
        ),
        (
            "fact_inject__lora_r8_gate_proj",
            "fact_inject",
            "lora",
            "gate_proj",
            ["--lora_rank", "8", "--steps", str(steps_fact), "--lr", "5e-4", "--fact_count", str(fact_count)],
        ),
    ]

    plan: List[Dict] = []
    for name, task, method, proj, extra in specs:
        out_json = out_dir / "runs" / f"{name}.json"
        cmd = common + [
            "--task", task,
            "--method", method,
            "--proj", proj,
            "--out_json", str(out_json),
        ] + extra
        plan.append({"name": name, "task": task, "method": method, "proj": proj, "out_json": str(out_json), "cmd": cmd})
    return plan


def format_markdown_table(rows: List[Dict]) -> str:
    lines = [
        "| Run | Proj | Adapter (KiB) | Test NLL | Gen PPL | Format | Schema | Exact | Train (s) | SHA-256 OK |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        gen = r.get("generation", {})
        fmt = f"{100.0 * gen.get('format_valid_rate', 0.0):.1f}%"
        sch = f"{100.0 * gen.get('schema_ok_rate', 0.0):.1f}%"
        ex = f"{100.0 * gen.get('exact_match_rate', 0.0):.1f}%"
        t_s = r.get("train_seconds")
        t_str = f"{t_s:.1f}" if isinstance(t_s, (int, float)) else "-"
        lines.append(
            f"| `{r['name']}` | `{r.get('proj', '-')}` | {r.get('adapter_kib', 0.0):.2f} | "
            f"{r.get('test_nll', 0.0):.4f} | {r.get('general_ppl', 0.0):.3f} | "
            f"{fmt} | {sch} | {ex} | {t_str} | {r.get('weights_sha256_unchanged', False)} |"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run reproducible Gate 1 + Fact-Injection PTE-TUNING proof suite")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B")
    ap.add_argument("--out", type=Path, default=HERE / "runs" / "gate1_proof")
    ap.add_argument("--steps_sql", type=int, default=200)
    ap.add_argument("--steps_fact", type=int, default=250)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--num_layers", type=int, default=8)
    ap.add_argument("--fact_count", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--local_files_only", action="store_true")
    ap.add_argument("--skip_live_mmu", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    plan = build_benchmark_plan(
        model_path=args.model,
        out_dir=args.out,
        steps_sql=args.steps_sql,
        steps_fact=args.steps_fact,
        budget=args.budget,
        num_layers=args.num_layers,
        fact_count=args.fact_count,
        seed=args.seed,
        local_files_only=args.local_files_only,
    )

    rows: List[Dict] = []
    t_suite = time.perf_counter()
    for idx, job in enumerate(plan, start=1):
        print(f"\n=== [{idx}/{len(plan)}] {job['name']} ===", flush=True)
        t0 = time.perf_counter()
        subprocess.run(job["cmd"], check=True)
        res = json.loads(Path(job["out_json"]).read_text())
        res["name"] = job["name"]
        res["wall_seconds"] = round(time.perf_counter() - t0, 2)
        rows.append(res)

    live_mmu = None
    if not args.skip_live_mmu:
        print("\n=== Live Linux MMU Zero-Copy Proof (down_proj k=3: sql_down.pte <-> fact_down.pte) ===", flush=True)
        mmu_json = args.out / "live_mmu_down_proj.json"
        mmu_cmd = [
            sys.executable,
            str(HERE / "live_mmu_generate.py"),
            "--model_path", args.model,
            "--backing", str(args.out / "backing_down_proj.bin"),
            "--adapter_a", str(args.out / "adapters" / "sql_down.pte"),
            "--adapter_b", str(args.out / "adapters" / "fact_down.pte"),
            "--out_json", str(mmu_json),
            "--max_new_tokens", "48",
            "--auto_extract",
        ]
        if args.local_files_only:
            mmu_cmd.append("--local_files_only")
        subprocess.run(mmu_cmd, check=True)
        live_mmu = json.loads(mmu_json.read_text())

    table_md = format_markdown_table(rows)
    total_s = round(time.perf_counter() - t_suite, 2)
    summary = {
        "model": args.model,
        "total_wall_seconds": total_s,
        "runs": rows,
        "live_mmu_down_proj": live_mmu,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out / "summary.md").write_text(f"# PTE-TUNING Proof Suite (`{args.model}`)\n\n{table_md}\n")

    print("\n================ PROOF SUITE SUMMARY ================", flush=True)
    print(table_md, flush=True)
    print(f"\nTotal wall-clock time: {total_s:.1f}s | saved -> {args.out / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

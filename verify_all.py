#!/usr/bin/env python3
"""Unified non-GPU verification suite for all five weird-silicon experiments."""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parent


def _has_avx2_linux() -> bool:
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        return False
    try:
        return " avx2 " in f" {Path('/proc/cpuinfo').read_text()} "
    except OSError:
        return False


def _run(
    name: str,
    cmd: List[str],
    cwd: Path = ROOT,
    env: Optional[dict] = None,
    verbose: bool = False,
) -> Tuple[str, str, float]:
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()
        print(f"[FAIL] {name} ({dt:.2f}s)\n{detail}", flush=True)
        return ("FAIL", name, dt)
    print(f"[PASS] {name} ({dt:.2f}s)", flush=True)
    if verbose and res.stdout.strip():
        print(res.stdout.strip(), flush=True)
    return ("PASS", name, dt)


def _skip(name: str, reason: str) -> Tuple[str, str, float]:
    print(f"[SKIP] {name} ({reason})", flush=True)
    return ("SKIP", name, 0.0)


def _has_module(py: str, mod: str) -> bool:
    return subprocess.run([py, "-c", f"import {mod}"], capture_output=True).returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify all 5 weird-silicon experiments locally")
    ap.add_argument("--verbose", "-v", action="store_true", help="Show command output on pass")
    args = ap.parse_args()

    py = sys.executable
    results: List[Tuple[str, str, float]] = []

    with tempfile.TemporaryDirectory(prefix="weird_silicon_verify_") as tmp_str:
        tmp = Path(tmp_str)

        # 01-silicon-bframe
        results.append(_run(
            "01-silicon-bframe: audit static_nn.h264 (0 residuals)",
            [py, str(ROOT / "01-silicon-bframe" / "audit_zero_residual.py"), str(ROOT / "01-silicon-bframe" / "static_nn.h264")],
            verbose=args.verbose,
        ))
        results.append(_run(
            "01-silicon-bframe: audit static_nn_128tile.h264 (0 residuals)",
            [py, str(ROOT / "01-silicon-bframe" / "audit_zero_residual.py"), str(ROOT / "01-silicon-bframe" / "static_nn_128tile.h264")],
            verbose=args.verbose,
        ))
        if shutil.which("ffmpeg"):
            results.append(_run(
                "01-silicon-bframe: run_demo.py --verify-bit-exact",
                [
                    py,
                    str(ROOT / "01-silicon-bframe" / "run_demo.py"),
                    "--verify-bit-exact",
                    "--output",
                    str(tmp / "denoised.png"),
                ],
                verbose=args.verbose,
            ))
            test_bit_exact = ROOT / "01-silicon-bframe" / "test_verify_bit_exact.py"
            if test_bit_exact.exists():
                results.append(_run(
                    "01-silicon-bframe: test_verify_bit_exact.py",
                    [py, str(test_bit_exact)],
                    verbose=args.verbose,
                ))
        else:
            results.append(_skip("01-silicon-bframe: run_demo + bit-exact tests", "ffmpeg not installed"))

        # 02-pte-tuning
        if _has_avx2_linux() and shutil.which("gcc"):
            pte_bin = tmp / "pte_mmu_demo"
            r_build = _run(
                "02-pte-tuning: compile pte_mmu_demo.c",
                ["gcc", "-O3", "-mavx2", "-mfma", "-fopenmp", str(ROOT / "02-pte-tuning" / "pte_mmu_demo.c"), "-o", str(pte_bin), "-lm"],
                verbose=args.verbose,
            )
            results.append(r_build)
            if r_build[0] == "PASS":
                env = os.environ.copy()
                env.setdefault("OMP_NUM_THREADS", "4")
                results.append(_run(
                    "02-pte-tuning: live Linux 4-KiB MMU synthetic demo",
                    [
                        str(pte_bin),
                        "--synthetic",
                        str(ROOT / "02-pte-tuning" / "adapters" / "adapter_sql_json.pte"),
                        str(ROOT / "02-pte-tuning" / "adapters" / "adapter_style_math.pte"),
                        "0",
                    ],
                    env=env,
                    verbose=args.verbose,
                ))
            test_pte_demo = ROOT / "02-pte-tuning" / "test_pte_mmu_demo.py"
            if test_pte_demo.exists():
                results.append(_run(
                    "02-pte-tuning: test_pte_mmu_demo.py",
                    [py, str(test_pte_demo)],
                    verbose=args.verbose,
                ))
        else:
            results.append(_skip("02-pte-tuning: pte_mmu_demo.c", "requires Linux x86-64 with AVX2 and gcc"))

        # 03-lop3-net
        test_compiler = ROOT / "03-lop3-net" / "test_compiler_audit.py"
        if test_compiler.exists():
            if _has_module(py, "numpy"):
                results.append(_run(
                    "03-lop3-net: test_compiler_audit.py (SASS LDG & tool resolution)",
                    [py, str(test_compiler)],
                    verbose=args.verbose,
                ))
            else:
                results.append(_skip("03-lop3-net: test_compiler_audit.py", "numpy not installed"))

        # 04-lazarus-crc
        results.append(_run(
            "04-lazarus-crc: proof/replay.py (4.29B GF(2) wheel resurrection)",
            [py, str(ROOT / "04-lazarus-crc" / "proof" / "replay.py")],
            verbose=args.verbose,
        ))
        if shutil.which("g++"):
            join_so = ROOT / "04-lazarus-crc" / "join.so"
            compile_cmd = ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(ROOT / "04-lazarus-crc" / "join.cpp"), "-lcrypto", "-lz", "-o", str(join_so)]
            r_join = _run("04-lazarus-crc: compile join.cpp", compile_cmd, verbose=args.verbose)
            results.append(r_join)
            if r_join[0] == "PASS":
                results.append(_run(
                    "04-lazarus-crc: test_join.py (160 exhaustive + collision tests)",
                    [py, str(ROOT / "04-lazarus-crc" / "test_join.py")],
                    cwd=ROOT / "04-lazarus-crc",
                    verbose=args.verbose,
                ))
        else:
            results.append(_skip("04-lazarus-crc: join.cpp + test_join.py", "g++ not installed"))

        # 05-codec-puppet
        if shutil.which("ffmpeg"):
            results.append(_run(
                "05-codec-puppet: verify_h264_puppet.py --cpu-only",
                [py, str(ROOT / "05-codec-puppet" / "verify_h264_puppet.py"), str(ROOT / "05-codec-puppet" / "demo" / "puppet_demo.h264"), "--cpu-only"],
                verbose=args.verbose,
            ))
            test_verify_cli = ROOT / "05-codec-puppet" / "test_verify_cli.py"
            if test_verify_cli.exists():
                results.append(_run(
                    "05-codec-puppet: test_verify_cli.py",
                    [py, str(test_verify_cli)],
                    verbose=args.verbose,
                ))
            if not (ROOT / "05-codec-puppet" / "core" / "avc_atlas.py").exists():
                results.append(_skip("05-codec-puppet: core/test_avc.py", "core/avc_atlas.py not present"))
            elif _has_module(py, "numpy"):
                results.append(_run(
                    "05-codec-puppet: core/test_avc.py",
                    [py, str(ROOT / "05-codec-puppet" / "core" / "test_avc.py")],
                    verbose=args.verbose,
                ))
            else:
                results.append(_skip("05-codec-puppet: core/test_avc.py", "numpy not installed"))
        else:
            results.append(_skip("05-codec-puppet: bitstream & codec tests", "ffmpeg not installed"))

        if not (ROOT / "05-codec-puppet" / "core" / "avc_atlas.py").exists():
            results.append(_skip("05-codec-puppet: core/test_model.py", "core/avc_atlas.py not present"))
        elif _has_module(py, "torch"):
            results.append(_run(
                "05-codec-puppet: core/test_model.py",
                [py, str(ROOT / "05-codec-puppet" / "core" / "test_model.py")],
                verbose=args.verbose,
            ))
        else:
            results.append(_skip("05-codec-puppet: core/test_model.py", "torch not installed"))

    passed = sum(1 for s, _, _ in results if s == "PASS")
    failed = sum(1 for s, _, _ in results if s == "FAIL")
    skipped = sum(1 for s, _, _ in results if s == "SKIP")
    total_s = sum(dt for _, _, dt in results)
    print(f"\nSummary: {passed} passed, {failed} failed, {skipped} skipped ({total_s:.2f}s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

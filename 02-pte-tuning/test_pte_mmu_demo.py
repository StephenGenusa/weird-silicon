"""Security and cleanup tests for 02-pte-tuning/pte_mmu_demo.c."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _can_run_pte_demo() -> bool:
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        return False
    if not shutil.which("gcc"):
        return False
    try:
        return " avx2 " in f" {Path('/proc/cpuinfo').read_text()} "
    except OSError:
        return False


class TestPteMmuDemo(unittest.TestCase):
    def test_source_has_no_shell_popen_or_system(self):
        src = (HERE / "pte_mmu_demo.c").read_text()
        self.assertNotIn("popen(", src)
        self.assertNotIn("system(", src)

    @unittest.skipUnless(_can_run_pte_demo(), "requires Linux x86-64 with AVX2 and gcc")
    def test_filename_with_shell_metacharacters_not_executed(self):
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            demo_bin = tmp / "pte_mmu_demo"
            subprocess.run(
                [
                    "gcc",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-O3",
                    "-mavx2",
                    "-mfma",
                    "-fopenmp",
                    str(HERE / "pte_mmu_demo.c"),
                    "-o",
                    str(demo_bin),
                    "-lm",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            sentinel = tmp / "injected_sentinel"
            # 96 MiB sparse backing file (zero disk blocks allocated) with shell metacharacters in name
            weird_backing = tmp / 'backing"$(touch injected_sentinel)".bin'
            with open(weird_backing, "wb") as f:
                f.truncate(12288 * 4096 * 2)

            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = "2"
            res = subprocess.run(
                [
                    str(demo_bin),
                    str(weird_backing),
                    str(HERE / "adapters" / "adapter_sql_json.pte"),
                    str(HERE / "adapters" / "adapter_style_math.pte"),
                    "0",
                ],
                cwd=str(tmp),
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertFalse(sentinel.exists(), "Shell metacharacters in backing filename were executed!")
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertIn("[UNCHANGED: PASS]", res.stdout)

    @unittest.skipUnless(_can_run_pte_demo(), "requires Linux x86-64 with AVX2 and gcc")
    def test_synthetic_backing_cleaned_up_on_invalid_out_json_error(self):
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            demo_bin = tmp / "pte_mmu_demo"
            subprocess.run(
                [
                    "gcc",
                    "-O3",
                    "-mavx2",
                    "-mfma",
                    "-fopenmp",
                    str(HERE / "pte_mmu_demo.c"),
                    "-o",
                    str(demo_bin),
                    "-lm",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            before = set(Path("/tmp").glob("pte_mmu_demo_synth_*"))
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = "2"
            # Pass an unwritable/nonexistent directory for out_json to force an error exit after creating synth file
            res = subprocess.run(
                [
                    str(demo_bin),
                    "--synthetic",
                    str(HERE / "adapters" / "adapter_sql_json.pte"),
                    str(HERE / "adapters" / "adapter_style_math.pte"),
                    "0",
                    str(tmp / "no_such_dir" / "out.json"),
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            after = set(Path("/tmp").glob("pte_mmu_demo_synth_*"))
            leaked = after - before
            for p in leaked:
                p.unlink(missing_ok=True)
            self.assertNotEqual(res.returncode, 0)
            self.assertEqual(leaked, set(), f"Leaked synthetic temp files on error: {leaked}")


if __name__ == "__main__":
    unittest.main()

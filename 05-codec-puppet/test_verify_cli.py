"""Tests for CODEC-PUPPET --cpu-only CLI reporting and non-hardcoded GPU handling."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class TestVerifyCLI(unittest.TestCase):
    def test_cpu_only_reports_nvdec_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            rep_path = Path(tmp) / "report.json"
            res = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "verify_h264_puppet.py"),
                    str(HERE / "demo" / "puppet_demo.h264"),
                    "--cpu-only",
                    "--out",
                    str(rep_path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertIn("NVDEC cuvid:    SKIPPED (--cpu-only)", res.stdout)
            self.assertIn("CPU vs NVDEC:   SKIPPED (--cpu-only)", res.stdout)
            self.assertNotIn("NVDEC cuvid:    ok=False", res.stdout)

            rep = json.loads(rep_path.read_text())
            self.assertTrue(rep["decoders"]["nvdec_skipped"])
            self.assertTrue(rep["verdict"]["overall_pass"])

    def test_run_py_does_not_hardcode_cuda_visible_devices_zero(self):
        src = (HERE / "core" / "run.py").read_text()
        self.assertNotIn('assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"', src)


if __name__ == "__main__":
    unittest.main()

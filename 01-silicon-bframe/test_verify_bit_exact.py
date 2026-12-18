"""Unit tests verifying CPU --verify-bit-exact against ITU-T H.264 §8.4.2.3.2 reference."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class TestBitExactVerification(unittest.TestCase):
    def test_run_demo_cpu_verify_bit_exact_runs_reference_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "denoised.png"
            res = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "run_demo.py"),
                    "--bitstream",
                    str(HERE / "static_nn_128tile.h264"),
                    "--hwaccel",
                    "none",
                    "--verify-bit-exact",
                    "--output",
                    str(out_png),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertIn("[verify]", res.stdout)
            self.assertIn("diff_pixels=0", res.stdout)
            self.assertTrue(out_png.exists())

    def test_verify_itu_reference_detects_single_pixel_corruption(self):
        from audit_zero_residual import verify_itu_reference

        with tempfile.TemporaryDirectory() as tmp:
            stream_path = Path(tmp) / "full.h264"
            out_png = Path(tmp) / "denoised.png"
            res = subprocess.run(
                [
                    sys.executable,
                    str(HERE / "run_demo.py"),
                    "--bitstream",
                    str(HERE / "static_nn_128tile.h264"),
                    "--hwaccel",
                    "none",
                    "--keep-stream",
                    str(stream_path),
                    "--output",
                    str(out_png),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            dec = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(stream_path), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                check=True,
                capture_output=True,
            )
            stream_bytes = stream_path.read_bytes()
            good_y = dec.stdout

            diff_ok, total_checked = verify_itu_reference(stream_bytes, good_y)
            self.assertGreater(total_checked, 0)
            self.assertEqual(diff_ok, 0)

            bad_y = bytearray(good_y)
            # Flip the last pixel of the final B-frame
            bad_y[-1] ^= 0x01
            diff_bad, _ = verify_itu_reference(stream_bytes, bytes(bad_y))
            self.assertGreater(diff_bad, 0)


if __name__ == "__main__":
    unittest.main()

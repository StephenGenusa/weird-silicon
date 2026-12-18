"""Unit tests for LOP3-NET CUDA tool resolution and SASS LDG weight-load auditing."""
from __future__ import annotations

import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))


class TestCompilerAudit(unittest.TestCase):
    def test_resolve_cuda_tool_prefers_env_then_cuda_home_then_path(self):
        from lop3_net.compiler import resolve_cuda_tool

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cuda_bin = root / "cuda" / "bin"
            cuda_bin.mkdir(parents=True)
            fake_nvcc = cuda_bin / "nvcc"
            fake_nvcc.write_text("#!/bin/sh\n")
            fake_nvcc.chmod(fake_nvcc.stat().st_mode | stat.S_IXUSR)

            override = root / "custom_nvcc"
            override.write_text("#!/bin/sh\n")
            override.chmod(override.stat().st_mode | stat.S_IXUSR)

            with mock.patch.dict(os.environ, {"LOP3_NVCC": str(override), "CUDA_HOME": str(root / "cuda")}, clear=False):
                self.assertEqual(resolve_cuda_tool("nvcc", "LOP3_NVCC"), str(override))

            env_no_override = {k: v for k, v in os.environ.items() if k != "LOP3_NVCC"}
            env_no_override["CUDA_HOME"] = str(root / "cuda")
            with mock.patch.dict(os.environ, env_no_override, clear=True):
                self.assertEqual(resolve_cuda_tool("nvcc", "LOP3_NVCC"), str(fake_nvcc))

            with mock.patch.dict(os.environ, {}, clear=True), mock.patch("shutil.which", return_value="/opt/bin/nvcc"):
                self.assertEqual(resolve_cuda_tool("nvcc", "LOP3_NVCC"), "/opt/bin/nvcc")

            # Must not hardcode cuda-12.8 when not found anywhere
            with mock.patch.dict(os.environ, {}, clear=True), mock.patch("shutil.which", return_value=None), mock.patch(
                "pathlib.Path.is_file", return_value=False
            ):
                resolved = resolve_cuda_tool("nvcc", "LOP3_NVCC")
                self.assertEqual(resolved, "nvcc")
                self.assertNotIn("cuda-12.8", resolved)

    def test_analyze_sass_real_head_has_zero_weight_ldgs(self):
        from lop3_net.compiler import analyze_sass_text

        sass_head = (Path(__file__).resolve().parent / "sass" / "lop3_fashion_mnist_sass_head.txt").read_text()
        stats, section = analyze_sass_text(sass_head, ptxas_log="", kernel_name="lop3_fashion_mnist_infer_fast")
        self.assertGreater(stats.ldg_count, 50)
        self.assertEqual(stats.weight_ldg_count, 0)
        self.assertEqual(stats.stl_count, 0)
        self.assertEqual(stats.ldl_count, 0)
        self.assertTrue(stats.fits_l1_icache)
        self.assertIn("Function : lop3_fashion_mnist_infer_fast", section)

    def test_analyze_sass_detects_non_input_weight_ldgs(self):
        from lop3_net.compiler import analyze_sass_text

        synthetic_sass = """
		Function : test_kernel
        /*0000*/ LEA R72, P0, R5, c[0x0][0x160], 0x2 ;
        /*0010*/ LDG.E.CONSTANT R54, [R72.64+0x80] ;
        /*0020*/ IADD3 R74, R72, 0x100, RZ ;
        /*0030*/ LDG.E.CONSTANT R55, [R74.64] ;
        /*0040*/ LEA R90, P0, R5, c[0x0][0x168], 0x2 ;
        /*0050*/ LDG.E R10, [R90.64] ;
        /*0060*/ LDG.E R11, [R200.64+0x10] ;
        /*0070*/ LOP3.LUT R72, R54, R55, R10, 0x96, !PT ;
        /*0080*/ LDG.E R12, [R72.64] ;
        /*0090*/ EXIT ;
        """
        stats, _ = analyze_sass_text(synthetic_sass, ptxas_log="", kernel_name="test_kernel")
        self.assertEqual(stats.ldg_count, 5)
        # R72 (from c[0x0][0x160]) and R74 (derived from R72) are valid input loads;
        # R90 (arg 1), R200 (untracked), and clobbered R72 are 3 non-input LDGs.
        self.assertEqual(stats.weight_ldg_count, 3)


if __name__ == "__main__":
    unittest.main()

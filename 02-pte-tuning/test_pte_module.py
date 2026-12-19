"""Unit and integration tests for generalized PTE-TUNING (arbitrary k-pages/row, projections, MMU parity, CLI)."""
from __future__ import annotations

import ctypes
import hashlib
import json
import platform
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _apply_pte_to_raw_bytes(raw_bytes: bytes, pte_path: Path) -> bytes:
    """Apply a binary .pte file directly to a raw 4-KiB-paged byte buffer (pure byte oracle)."""
    blob = pte_path.read_bytes()
    magic, version, mode, page_bytes, num_entries, _, _ = struct.unpack_from("<8sIIIIII", blob, 0)
    assert magic == b"PTEADPT1" and version == 1 and page_bytes == 4096
    out = bytearray(raw_bytes)
    offset = 32
    for _ in range(num_entries):
        dst_p, src_p = struct.unpack_from("<II", blob, offset)
        offset += 8
        out[dst_p * page_bytes : (dst_p + 1) * page_bytes] = raw_bytes[
            src_p * page_bytes : (src_p + 1) * page_bytes
        ]
        if mode == 1:
            out[src_p * page_bytes : (src_p + 1) * page_bytes] = raw_bytes[
                dst_p * page_bytes : (dst_p + 1) * page_bytes
            ]
    return bytes(out)


class _DummyMLP(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(inter, hidden, bias=False, dtype=torch.bfloat16)


class _DummyAttn(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)


class _DummyLayer(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.mlp = _DummyMLP(hidden, inter)
        self.self_attn = _DummyAttn(hidden)


class _DummyModel(nn.Module):
    def __init__(self, n_layers: int, hidden: int, inter: int):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_DummyLayer(hidden, inter) for _ in range(n_layers)])


class TestGeneralizedPTEModule(unittest.TestCase):
    def test_arbitrary_k_pages_per_row_and_multi_rows_byte_exact(self):
        from pte_module import PTEGateLinear, export_pte_file, prune_to_budget, tensor_sha256

        # (out_features, in_features, group_size) covering k=1, k=2, k=3, k=6 pages/row + 2 rows/page
        geometries = [
            (64, 2048, 8),    # k = 1 page/row (e.g. Qwen3-1.7B gate_proj)
            (64, 4096, 8),    # k = 2 pages/row (e.g. Qwen3-8B gate_proj)
            (64, 6144, 8),    # k = 3 pages/row (e.g. Qwen3-1.7B down_proj)
            (32, 12288, 8),   # k = 6 pages/row (e.g. Qwen3-8B down_proj)
            (128, 1024, 8),   # 2 rows/page (e.g. Qwen3-0.6B gate_proj)
        ]

        torch.manual_seed(123)
        for mode in ("swap", "remap"):
            for out_f, in_f, gsize in geometries:
                with self.subTest(mode=mode, out_f=out_f, in_f=in_f):
                    orig = nn.Linear(in_f, out_f, bias=False, dtype=torch.bfloat16)
                    sha0 = tensor_sha256(orig.weight)

                    pte = PTEGateLinear(orig, layer_idx=0, mode=mode, group_size=gsize, alpha_init=0.05, seed=7)
                    x = torch.randn(3, in_f, dtype=torch.bfloat16)

                    # Verify gradients flow to trainable routing logits while base weight stays frozen
                    pte.train()
                    y_train = pte(x)
                    y_train.float().pow(2).mean().backward()
                    grads = [p.grad.abs().sum().item() for p in pte.parameters() if p.requires_grad]
                    self.assertTrue(len(grads) > 0 and sum(grads) > 0.0)
                    self.assertFalse(pte.weight.requires_grad)

                    # Perturb logits so multiple non-identity page edits become active
                    with torch.no_grad():
                        for p in pte.parameters():
                            p.add_(torch.randn_like(p) * 3.0)

                    wrapped = {0: pte}
                    kept = prune_to_budget(wrapped, max_entries=16)
                    self.assertGreater(len(kept), 0)
                    pte.hard_eval = True

                    with tempfile.TemporaryDirectory() as tmp:
                        pte_path = Path(tmp) / "test.pte"
                        meta = export_pte_file(
                            pte_path,
                            wrapped,
                            kept,
                            layer_indices=[0],
                            hidden_size=in_f,
                            intermediate_size=out_f,
                            proj="mlp.down_proj" if in_f > out_f else "mlp.gate_proj",
                        )
                        self.assertEqual(meta["in_features"], in_f)
                        self.assertEqual(meta["out_features"], out_f)
                        self.assertEqual(meta["num_entries"], len(kept))

                        raw = orig.weight.detach().contiguous().view(torch.uint8).numpy().tobytes()
                        remapped_raw = _apply_pte_to_raw_bytes(raw, pte_path)
                        w_remapped = torch.frombuffer(bytearray(remapped_raw), dtype=torch.bfloat16).view(out_f, in_f)

                        with torch.no_grad():
                            y_pte = pte(x)
                            # Compare slice-accumulated BF16 math vs single-shot GEMM (exact up to BF16 accumulation)
                            # and verify exact equality when computed over the same k-slices
                            if in_f * 2 >= 4096:
                                k = (in_f * 2) // 4096
                                y_ref = sum(
                                    F.linear(x[:, s * 2048 : (s + 1) * 2048], w_remapped[:, s * 2048 : (s + 1) * 2048])
                                    for s in range(k)
                                )
                            else:
                                y_ref = F.linear(x, w_remapped)
                            self.assertTrue(torch.equal(y_pte, y_ref), f"Max diff: {(y_pte - y_ref).abs().max().item()}")

                    self.assertEqual(tensor_sha256(pte.weight), sha0)

    def test_wrap_model_pte_supports_multiple_projections(self):
        from pte_module import PTEGateLinear, get_layer_linear, wrap_model_pte

        model = _DummyModel(n_layers=2, hidden=2048, inter=6144)
        for proj, expected_in, expected_out in [
            ("gate_proj", 2048, 6144),
            ("mlp.up_proj", 2048, 6144),
            ("down_proj", 6144, 2048),
            ("self_attn.o_proj", 2048, 2048),
        ]:
            m = _DummyModel(n_layers=2, hidden=2048, inter=6144)
            wrapped = wrap_model_pte(m, [0, 1], proj=proj, mode="swap", group_size=8)
            self.assertEqual(sorted(wrapped.keys()), [0, 1])
            for idx in (0, 1):
                mod = get_layer_linear(m, idx, proj)
                self.assertIsInstance(mod, PTEGateLinear)
                self.assertEqual(mod.in_features, expected_in)
                self.assertEqual(mod.out_features, expected_out)
                self.assertEqual(mod.proj_path, wrapped[idx].proj_path)

    @unittest.skipUnless(platform.system() == "Linux" and shutil.which("gcc"), "requires Linux and gcc")
    def test_live_linux_mmu_parity_for_k3_down_proj(self):
        from live_mmu_generate import ensure_libpte_mmu, load_adapter_layout
        from pte_module import PTEGateLinear, export_pte_file, prune_to_budget

        torch.manual_seed(42)
        out_f, in_f = 64, 6144  # k = 3 pages/row (3 * 64 = 192 pages/layer)
        layers = [2, 5]
        linears = {l: nn.Linear(in_f, out_f, bias=False, dtype=torch.bfloat16) for l in layers}
        wrapped = {
            l: PTEGateLinear(linears[l], layer_idx=l, mode="swap", group_size=8, alpha_init=0.05, seed=l + 10)
            for l in layers
        }
        with torch.no_grad():
            for pte in wrapped.values():
                for p in pte.parameters():
                    p.add_(torch.randn_like(p) * 4.0)
        kept = prune_to_budget(wrapped, max_entries=24)
        for pte in wrapped.values():
            pte.hard_eval = True

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pte_path = tmp_dir / "down_k3.pte"
            export_pte_file(
                pte_path,
                wrapped,
                kept,
                layer_indices=layers,
                hidden_size=in_f,
                intermediate_size=out_f,
                proj="mlp.down_proj",
            )
            layout = load_adapter_layout(pte_path)
            self.assertEqual(layout["layer_indices"], layers)
            self.assertEqual(layout["proj"], "mlp.down_proj")
            self.assertEqual(layout["in_features"], in_f)
            self.assertEqual(layout["out_features"], out_f)
            self.assertEqual(layout["layer_bytes"], out_f * in_f * 2)

            backing_path = tmp_dir / "backing.bin"
            raw_all = b"".join(
                linears[l].weight.detach().contiguous().view(torch.uint8).numpy().tobytes() for l in layers
            )
            backing_path.write_bytes(raw_all)
            sha_before = hashlib.sha256(backing_path.read_bytes()).hexdigest()

            lib_path = ensure_libpte_mmu(tmp_dir / "libpte_mmu.so")
            lib = ctypes.CDLL(str(lib_path))
            lib.pte_open_ro.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
            lib.pte_open_ro.restype = ctypes.c_int
            lib.pte_mmap_base.argtypes = [ctypes.c_int, ctypes.c_size_t]
            lib.pte_mmap_base.restype = ctypes.c_void_p
            lib.pte_reset_base.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
            lib.pte_reset_base.restype = ctypes.c_int
            lib.pte_apply_file.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_char_p]
            lib.pte_apply_file.restype = ctypes.c_int
            lib.pte_munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            lib.pte_close.argtypes = [ctypes.c_int]

            sz = ctypes.c_size_t(0)
            fd = lib.pte_open_ro(str(backing_path).encode(), ctypes.byref(sz))
            self.assertGreaterEqual(fd, 0)
            va = lib.pte_mmap_base(fd, sz.value)
            self.assertIsNotNone(va)
            try:
                remaps = lib.pte_apply_file(va, fd, sz.value, str(pte_path).encode())
                self.assertGreater(remaps, 0)

                PyMemoryView_FromMemory = ctypes.pythonapi.PyMemoryView_FromMemory
                PyMemoryView_FromMemory.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int]
                PyMemoryView_FromMemory.restype = ctypes.py_object

                x = torch.randn(2, in_f, dtype=torch.bfloat16)
                layer_bytes = layout["layer_bytes"]
                for slot, l in enumerate(layers):
                    mv = PyMemoryView_FromMemory(va + slot * layer_bytes, layer_bytes, 0x100)
                    import warnings
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message="The given buffer is not writable")
                        w_mmu = torch.frombuffer(mv, dtype=torch.bfloat16).view(out_f, in_f)
                    y_mmu = sum(
                        F.linear(x[:, s * 2048 : (s + 1) * 2048], w_mmu[:, s * 2048 : (s + 1) * 2048])
                        for s in range(3)
                    )
                    with torch.no_grad():
                        y_pte = wrapped[l](x)
                    self.assertTrue(torch.equal(y_mmu, y_pte))
                    del w_mmu, mv

                self.assertEqual(lib.pte_reset_base(va, fd, sz.value), 0)
                sha_after = hashlib.sha256(backing_path.read_bytes()).hexdigest()
                self.assertEqual(sha_before, sha_after)
            finally:
                lib.pte_munmap(va, sz.value)
                lib.pte_close(fd)

    def test_legacy_adapter_meta_compatibility_and_no_forced_local_only(self):
        from live_mmu_generate import load_adapter_layout

        legacy_meta = load_adapter_layout(HERE / "adapters" / "adapter_sql_json.pte")
        self.assertEqual(legacy_meta["proj"], "mlp.gate_proj")
        self.assertEqual(legacy_meta["layer_indices"], [12, 15, 18, 21, 24, 27, 30, 33])
        self.assertEqual(legacy_meta["in_features"], 4096)
        self.assertEqual(legacy_meta["out_features"], 12288)
        self.assertEqual(legacy_meta["layer_bytes"], 12288 * 4096 * 2)

        train_src = (HERE / "train_eval.py").read_text()
        live_src = (HERE / "live_mmu_generate.py").read_text()
        self.assertNotIn("local_files_only=True", train_src)
        self.assertNotIn("local_files_only=True", live_src)

    def test_prompt_only_and_fact_inject_task_support(self):
        from train_eval import build_prompt_prefix, gen_fact_inject_examples, score_prediction

        # Prompt-only baseline prefixes exist for all tasks
        for task in ("sql_json", "style_math", "fact_inject"):
            pfx = build_prompt_prefix(task)
            self.assertIsInstance(pfx, str)
            self.assertGreater(len(pfx), 20)

        # Deterministic synthetic unseen-facts dataset (same facts asked via distinct train/test phrasings)
        tr1, te1 = gen_fact_inject_examples(n_facts=40, seed=42)
        tr2, te2 = gen_fact_inject_examples(n_facts=40, seed=42)
        self.assertEqual(tr1, tr2)
        self.assertEqual(te1, te2)
        self.assertEqual(len(te1), 40)
        self.assertGreaterEqual(len(tr1), 80)
        # Prompts differ between train phrasings and held-out test phrasings
        tr_prompts = {x["prompt"] for x in tr1}
        te_prompts = {x["prompt"] for x in te1}
        self.assertTrue(tr_prompts.isdisjoint(te_prompts))

        # Scoring works for fact_inject
        sample = te1[0]
        is_fmt, is_schema, is_exact = score_prediction("fact_inject", sample["target"].strip(), sample["target"].strip())
        self.assertEqual((is_fmt, is_schema, is_exact), (True, True, True))
        is_fmt2, is_schema2, is_exact2 = score_prediction("fact_inject", "FACT: wrong", sample["target"].strip())
        self.assertEqual((is_fmt2, is_schema2, is_exact2), (True, True, False))

    def test_proof_suite_plan_and_summary(self):
        from run_proof_suite import build_benchmark_plan, format_markdown_table

        plan = build_benchmark_plan(
            model_path="Qwen/Qwen3-1.7B",
            out_dir=Path("/tmp/out"),
            steps_sql=200,
            steps_fact=250,
            budget=2048,
            seed=42,
            local_files_only=True,
        )
        names = [job["name"] for job in plan]
        self.assertIn("sql_json__base", names)
        self.assertIn("sql_json__prompt_only", names)
        self.assertIn("sql_json__pte_swap_gate_proj", names)
        self.assertIn("sql_json__pte_swap_down_proj", names)
        self.assertIn("sql_json__lora_r8_gate_proj", names)
        self.assertIn("fact_inject__base", names)
        self.assertIn("fact_inject__pte_swap_down_proj", names)
        self.assertIn("fact_inject__lora_r8_gate_proj", names)

        rows = [
            {
                "name": "sql_json__base",
                "task": "sql_json",
                "method": "base",
                "proj": "mlp.gate_proj",
                "adapter_kib": 0.0,
                "test_nll": 1.5,
                "general_ppl": 6.0,
                "generation": {"format_valid_rate": 0.0, "schema_ok_rate": 0.0, "exact_match_rate": 0.0},
                "train_seconds": 0.0,
                "weights_sha256_unchanged": True,
            },
            {
                "name": "sql_json__pte_swap_down_proj",
                "task": "sql_json",
                "method": "pte",
                "proj": "mlp.down_proj",
                "adapter_kib": 16.0,
                "test_nll": 0.1,
                "general_ppl": 6.1,
                "generation": {"format_valid_rate": 1.0, "schema_ok_rate": 0.9, "exact_match_rate": 0.75},
                "train_seconds": 42.0,
                "weights_sha256_unchanged": True,
            },
        ]
        md = format_markdown_table(rows)
        self.assertIn("sql_json__pte_swap_down_proj", md)
        self.assertIn("16.0", md)
        self.assertIn("75.0%", md)

    def test_ab_comparison_byte_oracle_and_report(self):
        from pte_module import PTEGateLinear, export_pte_file, prune_to_budget
        from run_ab_comparison import apply_pte_bytes_to_model, format_ab_report

        torch.manual_seed(99)
        m = _DummyModel(n_layers=2, hidden=2048, inter=6144)
        # Keep an untouched copy of layer 0 weight for verification
        orig_w = m.model.layers[0].mlp.gate_proj.weight.detach().clone()
        pte = PTEGateLinear(m.model.layers[0].mlp.gate_proj, layer_idx=0, mode="swap", group_size=8, alpha_init=0.05)
        with torch.no_grad():
            for p in pte.parameters():
                p.add_(torch.randn_like(p) * 3.0)
        wrapped = {0: pte}
        kept = prune_to_budget(wrapped, max_entries=10)
        pte.hard_eval = True

        with tempfile.TemporaryDirectory() as tmp:
            pte_path = Path(tmp) / "ab.pte"
            export_pte_file(pte_path, wrapped, kept, layer_indices=[0], hidden_size=2048, intermediate_size=6144)
            apply_pte_bytes_to_model(m, pte_path)
            # Layer 0 weight in m must now match PTEGateLinear forward output identically
            x = torch.randn(2, 2048, dtype=torch.bfloat16)
            with torch.no_grad():
                self.assertTrue(torch.equal(m.model.layers[0].mlp.gate_proj(x), pte(x)))
                self.assertFalse(torch.equal(m.model.layers[0].mlp.gate_proj.weight, orig_w))

        md = format_ab_report([
            {
                "model": "Qwen/Qwen3-0.6B",
                "task": "sql_json",
                "codebase": "upstream (063d4e4)",
                "method": "pte_swap",
                "proj": "mlp.gate_proj",
                "adapter_kib": 5.57,
                "test_nll": 0.31,
                "general_ppl": 7.92,
                "format_valid_rate": 0.917,
                "exact_match_rate": 0.0,
                "train_seconds": 40.0,
            },
            {
                "model": "Qwen/Qwen3-0.6B",
                "task": "sql_json",
                "codebase": "ours (modified)",
                "method": "pte_swap",
                "proj": "mlp.gate_proj",
                "adapter_kib": 5.57,
                "test_nll": 0.31,
                "general_ppl": 7.92,
                "format_valid_rate": 0.917,
                "exact_match_rate": 0.0,
                "train_seconds": 39.5,
            },
        ])
        self.assertIn("upstream (063d4e4)", md)
        self.assertIn("ours (modified)", md)
        self.assertIn("Qwen/Qwen3-0.6B", md)

    def test_multi_projection_gate_plus_down_byte_exact(self):
        from pte_module import export_pte_file, get_layer_linear, prune_to_budget, wrap_model_pte_multi
        from run_ab_comparison import apply_pte_bytes_to_model

        torch.manual_seed(77)
        # Small model with gate_proj (k=1: 2048->64) and down_proj (k=3: 6144->64 -> wait: make inter=6144, hidden=2048? Too big for CPU test; use out=64 for both!)
        class _MiniLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = nn.Module()
                self.mlp.gate_proj = nn.Linear(2048, 64, bias=False, dtype=torch.bfloat16)  # k=1
                self.mlp.down_proj = nn.Linear(6144, 64, bias=False, dtype=torch.bfloat16)  # k=3

        class _MiniModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([_MiniLayer(), _MiniLayer()])

        m_pte = _MiniModel()
        m_ref = _MiniModel()
        m_ref.load_state_dict(m_pte.state_dict())

        wrapped = wrap_model_pte_multi(
            m_pte, [0, 1], projs=["gate_proj", "down_proj"], mode="swap", group_size=8, alpha_init=0.05, seed=11
        )
        self.assertEqual(len(wrapped), 4)
        with torch.no_grad():
            for pte in wrapped.values():
                for p in pte.parameters():
                    p.add_(torch.randn_like(p) * 4.0)

        kept = prune_to_budget(wrapped, max_entries=20)
        self.assertEqual(len(kept), 20)
        projs_in_kept = {e[8] for e in kept}
        self.assertEqual(projs_in_kept, {"mlp.gate_proj", "mlp.down_proj"})
        for pte in wrapped.values():
            pte.hard_eval = True

        with tempfile.TemporaryDirectory() as tmp:
            pte_path = Path(tmp) / "joint_gate_down.pte"
            meta = export_pte_file(
                pte_path, wrapped, kept, layer_indices=[0, 1], hidden_size=2048, intermediate_size=6144
            )
            self.assertEqual(len(meta["slots"]), 4)
            self.assertEqual(meta["projs"], ["mlp.gate_proj", "mlp.down_proj"])

            apply_pte_bytes_to_model(m_ref, pte_path)
            x_g = torch.randn(2, 2048, dtype=torch.bfloat16)
            x_d = torch.randn(2, 6144, dtype=torch.bfloat16)
            with torch.no_grad():
                for l in (0, 1):
                    y_g_pte = get_layer_linear(m_pte, l, "mlp.gate_proj")(x_g)
                    y_g_ref = get_layer_linear(m_ref, l, "mlp.gate_proj")(x_g)
                    self.assertTrue(torch.equal(y_g_pte, y_g_ref))

                    w_d_ref = get_layer_linear(m_ref, l, "mlp.down_proj").weight
                    y_d_ref = sum(
                        F.linear(x_d[:, s * 2048 : (s + 1) * 2048], w_d_ref[:, s * 2048 : (s + 1) * 2048])
                        for s in range(3)
                    )
                    y_d_pte = get_layer_linear(m_pte, l, "mlp.down_proj")(x_d)
                    self.assertTrue(torch.equal(y_d_pte, y_d_ref))

    @unittest.skipUnless(platform.system() == "Linux" and shutil.which("gcc"), "requires Linux and gcc")
    def test_live_mmu_generate_supports_multi_slot_gate_plus_down(self):
        from live_mmu_generate import (
            bind_slots_zero_copy,
            ensure_libpte_mmu,
            extract_backing_from_model,
            load_adapter_layout,
            unbind_slots,
        )
        from pte_module import export_pte_file, get_layer_linear, prune_to_budget, wrap_model_pte_multi

        torch.manual_seed(202)

        class _MiniLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = nn.Module()
                self.mlp.gate_proj = nn.Linear(2048, 64, bias=False, dtype=torch.bfloat16)  # k=1
                self.mlp.down_proj = nn.Linear(6144, 64, bias=False, dtype=torch.bfloat16)  # k=3

        class _MiniModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([_MiniLayer(), _MiniLayer()])

        m_pte = _MiniModel()
        m_live = _MiniModel()
        m_live.load_state_dict(m_pte.state_dict())

        wrapped = wrap_model_pte_multi(
            m_pte, [0, 1], projs=["gate_proj", "down_proj"], mode="swap", group_size=8, alpha_init=0.05, seed=3
        )
        with torch.no_grad():
            for pte in wrapped.values():
                for p in pte.parameters():
                    p.add_(torch.randn_like(p) * 3.0)
        kept = prune_to_budget(wrapped, max_entries=16)
        for pte in wrapped.values():
            pte.hard_eval = True

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pte_path = tmp_dir / "joint.pte"
            export_pte_file(pte_path, wrapped, kept, layer_indices=[0, 1], hidden_size=2048, intermediate_size=6144)

            layout = load_adapter_layout(pte_path)
            self.assertEqual(len(layout["slots"]), 4)
            expected_bytes = 2 * (64 * 2048 * 2 + 64 * 6144 * 2)
            self.assertEqual(layout["total_bytes"], expected_bytes)

            backing_path = tmp_dir / "joint_backing.bin"
            extract_backing_from_model(m_live, layout["slots"], backing_path)
            self.assertEqual(backing_path.stat().st_size, expected_bytes)
            sha_before = hashlib.sha256(backing_path.read_bytes()).hexdigest()

            lib_path = ensure_libpte_mmu(tmp_dir / "libpte_mmu.so")
            lib = ctypes.CDLL(str(lib_path))
            lib.pte_open_ro.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
            lib.pte_open_ro.restype = ctypes.c_int
            lib.pte_mmap_base.argtypes = [ctypes.c_int, ctypes.c_size_t]
            lib.pte_mmap_base.restype = ctypes.c_void_p
            lib.pte_reset_base.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
            lib.pte_reset_base.restype = ctypes.c_int
            lib.pte_apply_file.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_char_p]
            lib.pte_apply_file.restype = ctypes.c_int
            lib.pte_munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            lib.pte_close.argtypes = [ctypes.c_int]

            sz = ctypes.c_size_t(0)
            fd = lib.pte_open_ro(str(backing_path).encode(), ctypes.byref(sz))
            self.assertEqual(sz.value, expected_bytes)
            va = lib.pte_mmap_base(fd, sz.value)
            keep_mvs = bind_slots_zero_copy(m_live, va, layout["slots"])
            try:
                remaps = lib.pte_apply_file(va, fd, sz.value, str(pte_path).encode())
                self.assertEqual(remaps, 32)  # 16 swap pairs * 2 pages

                x_g = torch.randn(2, 2048, dtype=torch.bfloat16)
                x_d = torch.randn(2, 6144, dtype=torch.bfloat16)
                with torch.no_grad():
                    for l in (0, 1):
                        self.assertTrue(
                            torch.equal(
                                get_layer_linear(m_live, l, "mlp.gate_proj")(x_g),
                                get_layer_linear(m_pte, l, "mlp.gate_proj")(x_g),
                            )
                        )
                        w_d = get_layer_linear(m_live, l, "mlp.down_proj").weight
                        y_d_live = sum(
                            F.linear(x_d[:, s * 2048 : (s + 1) * 2048], w_d[:, s * 2048 : (s + 1) * 2048])
                            for s in range(3)
                        )
                        self.assertTrue(torch.equal(y_d_live, get_layer_linear(m_pte, l, "mlp.down_proj")(x_d)))

                self.assertEqual(lib.pte_reset_base(va, fd, sz.value), 0)
                self.assertEqual(hashlib.sha256(backing_path.read_bytes()).hexdigest(), sha_before)
            finally:
                unbind_slots(m_live, layout["slots"])
                del keep_mvs
                lib.pte_munmap(va, sz.value)
                lib.pte_close(fd)

    def test_minor_non_bugs_validation_and_extract_backing_cli(self):
        from extract_backing import extract_from_safetensors_dir
        from pte_module import PTEGateLinear

        # Clean ValueError on non-divisible group_size or non-aligned row_bytes
        lin_bad_group = nn.Linear(2048, 30, bias=False, dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            PTEGateLinear(lin_bad_group, layer_idx=0, mode="swap", group_size=8)

        lin_frac = nn.Linear(2560, 64, bias=False, dtype=torch.bfloat16)  # 5120 B = 1.25 pages/row
        with self.assertRaises(ValueError) as ctx:
            PTEGateLinear(lin_frac, layer_idx=0, mode="swap", group_size=8)
        self.assertIn("4096", str(ctx.exception))

        # Generalized extract_backing works on any safetensors model directory + multi-slot .pte.json
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model_dir = tmp_dir / "mini_model"
            model_dir.mkdir()
            w_g = torch.randn(64, 2048, dtype=torch.bfloat16)
            w_d = torch.randn(64, 6144, dtype=torch.bfloat16)
            save_file(
                {
                    "model.layers.0.mlp.gate_proj.weight": w_g,
                    "model.layers.0.mlp.down_proj.weight": w_d,
                },
                str(model_dir / "model.safetensors"),
            )
            slots = [
                {"layer_idx": 0, "proj": "mlp.gate_proj", "in_features": 2048, "out_features": 64, "pages": 64, "page_offset": 0, "bytes": 64 * 2048 * 2},
                {"layer_idx": 0, "proj": "mlp.down_proj", "in_features": 6144, "out_features": 64, "pages": 192, "page_offset": 64, "bytes": 64 * 6144 * 2},
            ]
            out_bin = tmp_dir / "out.bin"
            meta = extract_from_safetensors_dir(model_dir, slots, out_bin)
            self.assertEqual(out_bin.stat().st_size, (64 * 2048 + 64 * 6144) * 2)
            self.assertEqual(meta["total_bytes"], out_bin.stat().st_size)
            self.assertEqual(len(meta["slots"]), 2)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Core PTE-TUNING differentiable page-remapping / page-swapping module for frozen BF16 Linear layers.

Supports any 4-KiB page-aligned BF16 Linear projection:
- k pages per row (row_bytes == k * 4096, e.g. Qwen3-1.7B gate/up k=1, down k=3; Qwen3-8B gate/up k=2, down k=6)
- m rows per page (4096 % row_bytes == 0, e.g. Qwen3-0.6B gate/up m=2)
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PAGE_BYTES = 4096
BF16_PER_PAGE = PAGE_BYTES // 2  # 2048
PTE_MAGIC = b"PTEADPT1"
HEADER_FMT = "<8sIIIIII"  # magic(8), version(4), mode(4), page_bytes(4), num_entries(4), in_features(4), out_features(4) = 32 bytes
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 32

PROJ_ALIASES = {
    "gate_proj": "mlp.gate_proj",
    "up_proj": "mlp.up_proj",
    "down_proj": "mlp.down_proj",
    "q_proj": "self_attn.q_proj",
    "k_proj": "self_attn.k_proj",
    "v_proj": "self_attn.v_proj",
    "o_proj": "self_attn.o_proj",
}


def resolve_proj_path(proj: str) -> str:
    """Resolve short projection names ('gate_proj', 'down_proj', ...) to dotted layer paths."""
    return PROJ_ALIASES.get(proj, proj)


def get_layer_linear(model, layer_idx: int, proj: str = "mlp.gate_proj") -> nn.Module:
    """Fetch a named linear submodule on model.model.layers[layer_idx]."""
    mod = model.model.layers[layer_idx]
    for part in resolve_proj_path(proj).split("."):
        mod = getattr(mod, part)
    return mod


def set_layer_linear(model, layer_idx: int, proj: str, new_module: nn.Module) -> None:
    """Replace a named linear submodule on model.model.layers[layer_idx]."""
    parts = resolve_proj_path(proj).split(".")
    parent = model.model.layers[layer_idx]
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def tensor_sha256(t: torch.Tensor) -> str:
    """Exact SHA-256 of raw BF16 weight bytes on CPU."""
    raw = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def build_group_indices(
    weight_pages: torch.Tensor,
    group_size: int,
    strategy: str = "norm_diverse",
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Partition N pages into [N // group_size, group_size] disjoint groups.
    Returns (idx [num_groups, group_size], inv_idx [N]).
    """
    n_pages = weight_pages.shape[0]
    if n_pages % group_size != 0:
        raise ValueError(
            f"n_pages={n_pages} is not divisible by group_size={group_size} "
            f"(choose a group_size that divides {n_pages})"
        )
    num_groups = n_pages // group_size

    if strategy == "contiguous":
        perm = torch.arange(n_pages, dtype=torch.long)
    elif strategy == "norm_diverse":
        # Sort by L2 norm, then transpose-interleave so each group spans the full norm spectrum
        norms = weight_pages.float().norm(dim=-1).cpu()
        order = torch.argsort(norms)
        perm = order.view(group_size, num_groups).t().contiguous().view(-1)
    elif strategy == "random":
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n_pages, generator=g)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    idx = perm.view(num_groups, group_size)
    inv_idx = torch.empty(n_pages, dtype=torch.long)
    inv_idx[perm] = torch.arange(n_pages, dtype=torch.long)
    return idx, inv_idx


class PTEGateLinear(nn.Module):
    """Wraps any frozen 4-KiB page-aligned BF16 nn.Linear with differentiable Linux page remapping/swapping.

    Zero weight bytes are ever modified: self.weight is frozen (requires_grad=False).
    - If row_bytes == k * 4096 (k >= 1): each row spans k Linux 4-KiB pages; slice s remaps among slice-s pages
      (physical page indices r * k + s).
    - If 4096 % row_bytes == 0 (m = 4096 // row_bytes rows per page): pages remap among all out_features // m pages.
    """

    def __init__(
        self,
        orig_linear: nn.Linear,
        layer_idx: int,
        mode: str = "remap",          # "remap" (dst->src) or "swap" (pairwise a<->b)
        group_size: int = 32,
        strategy: str = "norm_diverse",
        alpha_init: float = 2.0,
        seed: int = 42,
        proj: str = "mlp.gate_proj",
    ):
        super().__init__()
        assert orig_linear.bias is None, f"Expected bias=None for PTE linear ({proj})"
        self.layer_idx = layer_idx
        self.mode = mode
        self.group_size = group_size
        self.proj_path = resolve_proj_path(proj)
        self.out_features, self.in_features = orig_linear.weight.shape
        self.register_buffer("weight", orig_linear.weight.detach())  # strictly frozen!
        self.weight.requires_grad_(False)

        elem_bytes = self.weight.element_size()
        row_bytes = self.in_features * elem_bytes
        if row_bytes >= PAGE_BYTES and row_bytes % PAGE_BYTES == 0:
            self.layout = "k_pages_per_row"
            self.num_slices = row_bytes // PAGE_BYTES
            self.pages_per_row: float = float(self.num_slices)
            self.pages_per_layer = self.out_features * self.num_slices
            self.num_groups_per_slice = self.out_features // group_size
            self.num_groups_per_half = self.num_groups_per_slice  # backwards-compatible alias
            elems_per_page = PAGE_BYTES // elem_bytes
            for s in range(self.num_slices):
                w_s = self.weight[:, s * elems_per_page : (s + 1) * elems_per_page]
                idx_s, inv_s = build_group_indices(
                    w_s, group_size, strategy, seed + layer_idx * self.num_slices + s
                )
                self.register_buffer(f"idx_{s}", idx_s.to(self.weight.device))
                self.register_buffer(f"inv_{s}", inv_s.to(self.weight.device))
            self._init_logits(self.num_groups_per_slice, num_slices=self.num_slices, alpha_init=alpha_init)
        elif PAGE_BYTES % row_bytes == 0:
            self.layout = "multi_rows_per_page"
            self.num_slices = 1
            self.rows_per_page = PAGE_BYTES // row_bytes
            self.pages_per_row = 1.0 / float(self.rows_per_page)
            self.pages_per_layer = self.out_features // self.rows_per_page
            elems_per_page = PAGE_BYTES // elem_bytes
            w_pages = self.weight.view(self.pages_per_layer, elems_per_page)
            idx_p, inv_p = build_group_indices(w_pages, group_size, strategy, seed + layer_idx)
            self.register_buffer("idx_0", idx_p.to(self.weight.device))
            self.register_buffer("inv_0", inv_p.to(self.weight.device))
            self.num_groups = self.pages_per_layer // group_size
            self.num_groups_per_slice = self.num_groups
            self._init_logits(self.num_groups, num_slices=1, alpha_init=alpha_init)
        else:
            raise ValueError(
                f"Unsupported row_bytes={row_bytes} for {PAGE_BYTES}-byte page alignment "
                f"(shape={tuple(self.weight.shape)}, proj={self.proj_path})"
            )

        self.tau = 1.0
        self.gumbel_scale = 0.0
        self.hard_eval = False
        self.identity_mode = False
        # Optional pruned hard override: list of length num_slices, each [num_groups, G] int64 target slot
        self.pruned_targets: Optional[List[torch.Tensor]] = None

    def _init_logits(self, num_groups: int, num_slices: int, alpha_init: float):
        G = self.group_size
        dev = self.weight.device
        if self.mode == "remap":
            eye = torch.eye(G, device=dev, dtype=torch.float32) * alpha_init
            base = eye.unsqueeze(0).expand(num_groups, G, G).clone()
            self.slice_logits = nn.ParameterList([nn.Parameter(base.clone()) for _ in range(num_slices)])
        elif self.mode == "swap":
            # 1 identity + C(G, 2) pairwise swaps per group
            pairs = [(u, v) for u in range(G) for v in range(u + 1, G)]
            self.num_opts = 1 + len(pairs)
            basis = torch.zeros(self.num_opts, G, G, device=dev, dtype=torch.float32)
            basis[0] = torch.eye(G, device=dev)
            for k, (u, v) in enumerate(pairs, start=1):
                basis[k] = torch.eye(G, device=dev)
                basis[k, u, u] = 0.0
                basis[k, v, v] = 0.0
                basis[k, u, v] = 1.0
                basis[k, v, u] = 1.0
            self.register_buffer("swap_basis", basis)
            self.swap_pairs = pairs
            init_vec = torch.zeros(num_groups, self.num_opts, device=dev, dtype=torch.float32)
            init_vec[:, 0] = alpha_init
            self.slice_logits = nn.ParameterList([nn.Parameter(init_vec.clone()) for _ in range(num_slices)])
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _routing_matrix(self, logits: torch.Tensor, pruned_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Returns routing matrix P of shape [num_groups, G, G] (in weight dtype for fast matmul)."""
        G = self.group_size
        if pruned_idx is not None:
            return F.one_hot(pruned_idx, num_classes=G).to(dtype=self.weight.dtype)

        if self.mode == "remap":
            if self.hard_eval or not self.training:
                hard_idx = logits.argmax(dim=-1)
                return F.one_hot(hard_idx, num_classes=G).to(dtype=self.weight.dtype)
            noisy = logits
            if self.gumbel_scale > 0.0:
                u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
                gumbel = -torch.log(-torch.log(u))
                noisy = logits + self.gumbel_scale * gumbel
            p_soft = F.softmax(noisy / self.tau, dim=-1)
            hard_idx = noisy.argmax(dim=-1)
            p_hard = F.one_hot(hard_idx, num_classes=G).to(dtype=p_soft.dtype)
            p_ste = p_hard - p_soft.detach() + p_soft
            return p_ste.to(dtype=self.weight.dtype)
        else:
            if self.hard_eval or not self.training:
                opt = logits.argmax(dim=-1)
                return self.swap_basis[opt].to(dtype=self.weight.dtype)
            noisy = logits
            if self.gumbel_scale > 0.0:
                u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
                gumbel = -torch.log(-torch.log(u))
                noisy = logits + self.gumbel_scale * gumbel
            probs = F.softmax(noisy / self.tau, dim=-1)
            opt = noisy.argmax(dim=-1)
            probs_hard = F.one_hot(opt, num_classes=self.num_opts).to(dtype=probs.dtype)
            probs_ste = probs_hard - probs.detach() + probs
            P = torch.einsum("go,oij->gij", probs_ste, self.swap_basis)
            return P.to(dtype=self.weight.dtype)

    def expected_active_edits(self) -> torch.Tensor:
        """Differentiable expected number of non-identity page remaps (or swaps)."""
        def _count(logits: torch.Tensor) -> torch.Tensor:
            p = F.softmax(logits / self.tau, dim=-1)
            if self.mode == "remap":
                diag = torch.diagonal(p, dim1=-2, dim2=-1)
                return (1.0 - diag).sum()
            return (1.0 - p[:, 0]).sum()

        return sum(_count(logits) for logits in self.slice_logits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.identity_mode:
            return F.linear(x, self.weight)
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        N = x2d.shape[0]

        if self.layout == "k_pages_per_row":
            elems_per_page = PAGE_BYTES // self.weight.element_size()
            out: Optional[torch.Tensor] = None
            for s in range(self.num_slices):
                c0 = s * elems_per_page
                c1 = c0 + elems_per_page
                h_s = F.linear(x2d[:, c0:c1], self.weight[:, c0:c1])  # [N, out_features]
                idx_s = getattr(self, f"idx_{s}")
                inv_s = getattr(self, f"inv_{s}")
                pruned_s = None if self.pruned_targets is None else self.pruned_targets[s]
                p_s = self._routing_matrix(self.slice_logits[s], pruned_s)
                h_g = h_s[:, idx_s]  # [N, num_groups, G]
                h_out = torch.einsum("ngj,gkj->ngk", h_g, p_s).reshape(N, self.out_features)[:, inv_s]
                out = h_out if out is None else (out + h_out)
            return out.reshape(*orig_shape, self.out_features)
        else:
            h = F.linear(x2d, self.weight)  # [N, out_features]
            h_pages = h.view(N, self.pages_per_layer, self.rows_per_page)
            pruned_0 = None if self.pruned_targets is None else self.pruned_targets[0]
            pp = self._routing_matrix(self.slice_logits[0], pruned_0)
            idx_0 = getattr(self, "idx_0")
            inv_0 = getattr(self, "inv_0")
            hg = h_pages[:, idx_0, :]  # [N, num_groups, G, rows_per_page]
            h_out = torch.einsum("ngjr,gkj->ngkr", hg, pp).reshape(N, self.pages_per_layer, self.rows_per_page)
            h_out = h_out[:, inv_0, :].reshape(N, self.out_features)
            return h_out.reshape(*orig_shape, self.out_features)

    @torch.no_grad()
    def count_hard_edits(self) -> int:
        """Fast GPU-only count of active non-identity hard edits (zero CPU loops)."""
        G = self.group_size

        def _cnt(logits: torch.Tensor) -> int:
            if self.mode == "remap":
                am = logits.argmax(dim=-1)
                ref = torch.arange(G, device=logits.device).unsqueeze(0)
                return int((am != ref).sum().item())
            return int((logits.argmax(dim=-1) > 0).sum().item())

        return sum(_cnt(logits) for logits in self.slice_logits)

    @torch.no_grad()
    def extract_candidates(self) -> List[Tuple]:
        """Vectorized extraction of all active non-identity edits (single GPU->CPU copy per slice)."""
        edits = []
        G = self.group_size

        def _scan(logits: torch.Tensor, idx: torch.Tensor, slice_id: int, page_stride: int, page_offset: int):
            l_cpu = logits.detach().float().cpu()
            idx_cpu = idx.detach().cpu()
            if self.mode == "remap":
                am = l_cpu.argmax(dim=-1)  # [num_groups, G]
                ref = torch.arange(G).unsqueeze(0)
                nz = (am != ref).nonzero(as_tuple=False)
                for row in nz.tolist():
                    g, dst_s = row[0], row[1]
                    src_s = int(am[g, dst_s].item())
                    margin = float((l_cpu[g, dst_s, src_s] - l_cpu[g, dst_s, dst_s]).item())
                    dst_page = int(idx_cpu[g, dst_s].item()) * page_stride + page_offset
                    src_page = int(idx_cpu[g, src_s].item()) * page_stride + page_offset
                    edits.append((margin, self.layer_idx, slice_id, g, dst_s, src_s, dst_page, src_page, self.proj_path))
            else:
                am = l_cpu.argmax(dim=-1)
                nz = (am > 0).nonzero(as_tuple=False).squeeze(-1).tolist()
                if isinstance(nz, int):
                    nz = [nz]
                for g in nz:
                    opt = int(am[g].item())
                    u, v = self.swap_pairs[opt - 1]
                    margin = float((l_cpu[g, opt] - l_cpu[g, 0]).item())
                    page_a = int(idx_cpu[g, u].item()) * page_stride + page_offset
                    page_b = int(idx_cpu[g, v].item()) * page_stride + page_offset
                    edits.append((margin, self.layer_idx, slice_id, g, u, v, page_a, page_b, self.proj_path))

        stride = self.num_slices if self.layout == "k_pages_per_row" else 1
        for s in range(self.num_slices):
            _scan(self.slice_logits[s], getattr(self, f"idx_{s}"), s, stride, s if stride > 1 else 0)
        return edits

    @torch.no_grad()
    def apply_pruned_edits(self, kept_edits: List[Tuple]):
        """Lock exact hard routing targets from a pruned list of edits for this layer."""
        G = self.group_size
        dev = self.weight.device
        ng = self.num_groups_per_slice
        targets = [torch.arange(G, device=dev).unsqueeze(0).expand(ng, G).clone() for _ in range(self.num_slices)]
        for e in kept_edits:
            _, layer_idx, slice_id, g, s0, s1, _, _ = e[:8]
            if layer_idx != self.layer_idx:
                continue
            if len(e) >= 9 and e[8] != self.proj_path:
                continue
            tgt = targets[slice_id]
            if self.mode == "remap":
                tgt[g, s0] = s1
            else:
                tgt[g, s0] = s1
                tgt[g, s1] = s0
        self.pruned_targets = targets

    @torch.no_grad()
    def clear_pruned(self):
        self.pruned_targets = None


PTELinear = PTEGateLinear


def wrap_model_pte(
    model,
    layer_indices: List[int],
    mode: str = "remap",
    group_size: int = 32,
    strategy: str = "norm_diverse",
    alpha_init: float = 2.0,
    seed: int = 42,
    proj: str = "mlp.gate_proj",
) -> Dict[int, PTEGateLinear]:
    """Freeze entire model and replace selected layers' target projection with PTEGateLinear."""
    for p in model.parameters():
        p.requires_grad_(False)
    proj_path = resolve_proj_path(proj)
    wrapped = {}
    for idx in layer_indices:
        orig = get_layer_linear(model, idx, proj_path)
        pte = PTEGateLinear(
            orig,
            idx,
            mode=mode,
            group_size=group_size,
            strategy=strategy,
            alpha_init=alpha_init,
            seed=seed,
            proj=proj_path,
        )
        set_layer_linear(model, idx, proj_path, pte)
        wrapped[idx] = pte
    return wrapped


def wrap_model_pte_multi(
    model,
    layer_indices: List[int],
    projs: List[str],
    mode: str = "remap",
    group_size: int = 32,
    strategy: str = "norm_diverse",
    alpha_init: float = 2.0,
    seed: int = 42,
) -> Dict[Tuple[int, str], PTEGateLinear]:
    """Freeze entire model and wrap multiple target projections across selected layers."""
    for p in model.parameters():
        p.requires_grad_(False)
    proj_paths = [resolve_proj_path(p) for p in projs]
    wrapped: Dict[Tuple[int, str], PTEGateLinear] = {}
    for p_ord, proj_path in enumerate(proj_paths):
        for idx in layer_indices:
            orig = get_layer_linear(model, idx, proj_path)
            pte = PTEGateLinear(
                orig,
                idx,
                mode=mode,
                group_size=group_size,
                strategy=strategy,
                alpha_init=alpha_init,
                seed=seed + p_ord * 10007,
                proj=proj_path,
            )
            set_layer_linear(model, idx, proj_path, pte)
            wrapped[(idx, proj_path)] = pte
    return wrapped


def prune_to_budget(wrapped: Dict, max_entries: int) -> List[Tuple]:
    """Prune active discrete page edits across all wrapped layers to <= max_entries by confidence margin."""
    all_edits = []
    for pte in wrapped.values():
        all_edits.extend(pte.extract_candidates())
    all_edits.sort(key=lambda x: x[0], reverse=True)
    kept = all_edits[:max_entries]
    for pte in wrapped.values():
        pte.apply_pruned_edits(kept)
    return kept


def export_pte_file(
    path: Path,
    wrapped: Dict,
    kept_edits: List[Tuple],
    layer_indices: List[int],
    hidden_size: int,
    intermediate_size: int,
    proj: Optional[str] = None,
) -> Dict:
    """Export binary .pte adapter file (32-byte header + 8 bytes per entry: uint32 global_dst, uint32 global_src).
    Supports both single-projection and multi-projection wrapped dicts via contiguous page slots.
    """
    first_pte = next(iter(wrapped.values()))
    mode_int = 0 if first_pte.mode == "remap" else 1

    # Determine canonical ordered list of (layer_idx, proj_path, pte) slots
    projs_ordered: List[str] = []
    for pte in wrapped.values():
        if pte.proj_path not in projs_ordered:
            projs_ordered.append(pte.proj_path)

    pte_by_key = {(pte.layer_idx, pte.proj_path): pte for pte in wrapped.values()}
    slots = []
    slot_page_offset: Dict[Tuple[int, str], int] = {}
    cur_page = 0
    for p_path in projs_ordered:
        for l_idx in layer_indices:
            pte = pte_by_key[(l_idx, p_path)]
            slot_page_offset[(l_idx, p_path)] = cur_page
            n_pages = int(pte.pages_per_layer)
            slots.append({
                "layer_idx": int(l_idx),
                "proj": p_path,
                "in_features": int(pte.in_features),
                "out_features": int(pte.out_features),
                "pages": n_pages,
                "page_offset": cur_page,
                "bytes": int(pte.out_features) * int(pte.in_features) * int(pte.weight.element_size()),
            })
            cur_page += n_pages

    proj_path = resolve_proj_path(proj) if proj is not None else (
        projs_ordered[0] if len(projs_ordered) == 1 else ",".join(projs_ordered)
    )
    in_features = int(first_pte.in_features)
    out_features = int(first_pte.out_features)
    elem_bytes = int(first_pte.weight.element_size())

    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        HEADER_FMT,
        PTE_MAGIC,
        1,
        mode_int,
        PAGE_BYTES,
        len(kept_edits),
        in_features,
        out_features,
    )
    payload = bytearray()
    for e in kept_edits:
        _, layer_idx, _, _, _, _, local_dst, local_src = e[:8]
        e_proj = e[8] if len(e) >= 9 else projs_ordered[0]
        base_pg = slot_page_offset[(layer_idx, e_proj)]
        payload.extend(struct.pack("<II", base_pg + local_dst, base_pg + local_src))

    path.write_bytes(header + bytes(payload))
    meta = {
        "file": str(path),
        "bytes": len(header) + len(payload),
        "kib": round((len(header) + len(payload)) / 1024.0, 3),
        "mode": first_pte.mode,
        "proj": proj_path,
        "projs": projs_ordered,
        "slots": slots,
        "total_pages": cur_page,
        "num_entries": len(kept_edits),
        "layer_indices": layer_indices,
        "pages_per_layer": first_pte.pages_per_layer,
        "pages_per_row": first_pte.pages_per_row,
        "in_features": in_features,
        "out_features": out_features,
        "layer_bytes": out_features * in_features * elem_bytes,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
    }
    meta_path = path.with_suffix(".pte.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return meta

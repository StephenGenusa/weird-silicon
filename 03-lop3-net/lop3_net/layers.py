"""
LOP3-NET: 3-input Differentiable Logic Gate Neural Network (8-param trilinear LUT-3).
Supports both direct-3-input Layer 0 (3x spatial receptive field per branch) and
register-resident multi-branch execution with 0 bytes of weight VRAM.
MIT License.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def encode_thermometer(x: torch.Tensor, thresholds: Tuple[float, ...]) -> torch.Tensor:
    """Convert continuous inputs x in [0, 1] of shape (N, ...) into binary (N, D * len(thresholds))."""
    x_flat = x.reshape(x.shape[0], -1)
    parts = [(x_flat > t).to(torch.float32) for t in thresholds]
    return torch.cat(parts, dim=1)


def pack_bits_swar(x_bin: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Pack binary features x_bin of shape (N, N_in) with values in {0, 1}
    into warp-tiled 32-way SWAR bit-sliced uint32 array of shape (num_warps, N_in, 32)
    where W = ceil(N / 32) and num_warps = ceil(W / 32).
    Guarantees 100% coalesced 128-byte warp loads AND compile-time constant byte offsets
    (feat_idx * 128B) -> ZERO IMAD.WIDE pointer arithmetic.
    """
    assert x_bin.ndim == 2
    n_samples, n_in = x_bin.shape
    w = (n_samples + 31) // 32
    num_warps = (w + 31) // 32
    w_padded = num_warps * 32
    pad = w_padded * 32 - n_samples
    if pad > 0:
        x_pad = np.pad(x_bin, ((0, pad), (0, 0)), mode="constant", constant_values=0)
    else:
        x_pad = x_bin
    bits = (x_pad.reshape(w_padded, 32, n_in) > 0.5).astype(np.uint32)
    shifts = (np.uint32(1) << np.arange(32, dtype=np.uint32)).reshape(1, 32, 1)
    packed = np.bitwise_or.reduce(bits * shifts, axis=1)  # (w_padded, n_in)
    tiled = packed.reshape(num_warps, 32, n_in).transpose(0, 2, 1)
    return np.ascontiguousarray(tiled, dtype=np.uint32), w


def unpack_pred_bits(pred_bits: np.ndarray, n_samples: int) -> np.ndarray:
    """Unpack 4-bit bit-sliced predictions of shape (4, W) to uint8 (n_samples,)."""
    w = pred_bits.shape[1]
    out = np.zeros(w * 32, dtype=np.uint8)
    for lane in range(32):
        cls = (
            (((pred_bits[0] >> lane) & 1) << 0)
            | (((pred_bits[1] >> lane) & 1) << 1)
            | (((pred_bits[2] >> lane) & 1) << 2)
            | (((pred_bits[3] >> lane) & 1) << 3)
        ).astype(np.uint8)
        out[lane::32] = cls
    return out[:n_samples]


class LUT3Layer(nn.Module):
    """
    Single 3-input differentiable logic gate layer.
    Matches NVIDIA PTX lop3.b32 / SASS LOP3.LUT exact bit order:
    m = 4*a + 2*b + c (ta=0xF0, tb=0xCC, tc=0xAA).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        wire_a: torch.Tensor,
        wire_b: torch.Tensor,
        wire_c: torch.Tensor,
        init_std: float = 0.25,
        residual_bias: float = 0.0,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.register_buffer("wire_a", wire_a.to(torch.long))
        self.register_buffer("wire_b", wire_b.to(torch.long))
        self.register_buffer("wire_c", wire_c.to(torch.long))

        theta = torch.randn(out_dim, 8) * init_std
        if residual_bias > 0.0:
            pass_mask = torch.tensor([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0])
            theta = theta + residual_bias * pass_mask.unsqueeze(0)
        self.theta = nn.Parameter(theta)

    @torch.no_grad()
    def export_imm8(self) -> np.ndarray:
        bits = (self.theta.detach().cpu().numpy() > 0.0).astype(np.uint8)
        imm8 = np.zeros(self.out_dim, dtype=np.uint8)
        for m in range(8):
            imm8 |= (bits[:, m] << m).astype(np.uint8)
        return imm8

    @torch.no_grad()
    def forward_discrete(self, x_bits: torch.Tensor) -> torch.Tensor:
        a = x_bits[:, self.wire_a].to(torch.int64)
        b = x_bits[:, self.wire_b].to(torch.int64)
        c = x_bits[:, self.wire_c].to(torch.int64)
        idx = (a << 2) | (b << 1) | c
        bits = (self.theta > 0.0).to(torch.uint8)
        gate_ids = torch.arange(self.out_dim, device=x_bits.device).unsqueeze(0)
        return bits[gate_ids, idx]


def _make_balanced_wires(in_dim: int, out_dim: int, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    perm = np.concatenate([rng.permutation(in_dim) for _ in range((out_dim + in_dim - 1) // in_dim)])
    wa = perm[:out_dim].astype(np.int64)
    wb = np.empty(out_dim, dtype=np.int64)
    wc = np.empty(out_dim, dtype=np.int64)
    for g in range(out_dim):
        a_i = int(wa[g])
        b_i = int(rng.integers(0, in_dim - 1))
        if b_i >= a_i:
            b_i += 1
        c_i = int(rng.integers(0, in_dim - 2))
        lo, hi = (a_i, b_i) if a_i < b_i else (b_i, a_i)
        if c_i >= lo:
            c_i += 1
        if c_i >= hi:
            c_i += 1
        wb[g], wc[g] = b_i, c_i
    return torch.from_numpy(wa), torch.from_numpy(wb), torch.from_numpy(wc)


class BranchSubNet(nn.Module):
    """
    A register-resident branch.
    If direct_input=True: Layer 0 wires directly to 3*width global input bits (loaded on-the-fly).
    If direct_input=False: Loads k_in input bits once into registers, then runs depth layers.
    """

    def __init__(
        self,
        in_dim: int,
        width: int,
        depth: int,
        num_classes: int,
        votes_per_class: int,
        rng: np.random.Generator,
        direct_input: bool = True,
        active_ids: Optional[np.ndarray] = None,
        k_in: int = 60,
        init_std: float = 0.25,
        residual_bias: float = 0.0,
    ):
        super().__init__()
        self.direct_input = bool(direct_input)
        self.in_dim = int(in_dim)
        self.width = int(width)
        self.depth = int(depth)
        self.num_classes = int(num_classes)
        self.votes_per_class = int(votes_per_class)
        self.out_dim = num_classes * votes_per_class

        pool = active_ids if active_ids is not None else np.arange(in_dim, dtype=np.int64)
        layers: List[LUT3Layer] = []

        if self.direct_input:
            self.register_buffer("input_indices", torch.empty(0, dtype=torch.long))
            self.k_in = 0
            # Layer 0: 3 distinct active input bits per gate (full-image receptive field!)
            wa = np.empty(width, dtype=np.int64)
            wb = np.empty(width, dtype=np.int64)
            wc = np.empty(width, dtype=np.int64)
            for g in range(width):
                triple = rng.choice(pool, size=3, replace=False)
                wa[g], wb[g], wc[g] = int(triple[0]), int(triple[1]), int(triple[2])
            layers.append(
                LUT3Layer(
                    in_dim,
                    width if depth > 1 else self.out_dim,
                    torch.from_numpy(wa),
                    torch.from_numpy(wb),
                    torch.from_numpy(wc),
                    init_std=init_std,
                    residual_bias=0.0,
                )
            )
            cur_dim = width
            start_l = 1
        else:
            sel = np.sort(rng.choice(pool, size=min(k_in, len(pool)), replace=False)).astype(np.int64)
            self.register_buffer("input_indices", torch.from_numpy(sel))
            self.k_in = int(len(sel))
            cur_dim = self.k_in
            start_l = 0

        for l_idx in range(start_l, depth):
            next_dim = self.out_dim if l_idx == depth - 1 else width
            wa, wb, wc = _make_balanced_wires(cur_dim, next_dim, rng)
            layers.append(
                LUT3Layer(
                    cur_dim,
                    next_dim,
                    wa,
                    wb,
                    wc,
                    init_std=init_std,
                    residual_bias=residual_bias if l_idx > 0 else 0.0,
                )
            )
            cur_dim = next_dim
        self.layers = nn.ModuleList(layers)

    @torch.no_grad()
    def forward_discrete(self, x_bits: torch.Tensor) -> torch.Tensor:
        h = x_bits if self.direct_input else x_bits[:, self.input_indices]
        for layer in self.layers:
            h = layer.forward_discrete(h)
        return h


class MultiBranchLOP3Net(nn.Module):
    """
    Register-resident, L1-I-cache-resident LOP3-NET with vectorized PyTorch training.
    """

    def __init__(
        self,
        in_dim: int,
        num_classes: int = 10,
        num_branches: int = 16,
        k_in: int = 60,
        width: int = 60,
        depth: int = 3,
        votes_per_class: int = 6,
        direct_input: bool = True,
        active_ids: Optional[np.ndarray] = None,
        thresholds: Tuple[float, ...] = (0.12, 0.55),
        group_temp: float = 8.0,
        seed: int = 42,
        init_std: float = 0.25,
        residual_bias: float = 0.0,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_classes = int(num_classes)
        self.num_branches = int(num_branches)
        self.k_in = int(k_in)
        self.width = int(width)
        self.depth = int(depth)
        self.votes_per_class = int(votes_per_class)
        self.direct_input = bool(direct_input)
        self.thresholds = tuple(float(t) for t in thresholds)
        self.group_temp = float(group_temp)

        rng = np.random.default_rng(seed)
        branches = [
            BranchSubNet(
                in_dim=in_dim,
                width=width,
                depth=depth,
                num_classes=num_classes,
                votes_per_class=votes_per_class,
                rng=rng,
                direct_input=direct_input,
                active_ids=active_ids,
                k_in=k_in,
                init_std=init_std,
                residual_bias=residual_bias,
            )
            for _ in range(num_branches)
        ]
        self.branches = nn.ModuleList(branches)

        # Precompute flattened cross-branch wiring buffers for ultra-fast vectorized GPU training
        if not direct_input:
            self.register_buffer(
                "_all_in_idx",
                torch.cat([br.input_indices for br in self.branches], dim=0),
            )
        else:
            self.register_buffer("_all_in_idx", torch.empty(0, dtype=torch.long))

        for l_idx in range(depth):
            if l_idx == 0 and direct_input:
                wa = torch.cat([br.layers[0].wire_a for br in self.branches], dim=0)
                wb = torch.cat([br.layers[0].wire_b for br in self.branches], dim=0)
                wc = torch.cat([br.layers[0].wire_c for br in self.branches], dim=0)
            else:
                d_in = k_in if l_idx == 0 else width
                offs = torch.arange(num_branches, dtype=torch.long) * d_in
                wa = torch.cat([br.layers[l_idx].wire_a + offs[b] for b, br in enumerate(self.branches)], dim=0)
                wb = torch.cat([br.layers[l_idx].wire_b + offs[b] for b, br in enumerate(self.branches)], dim=0)
                wc = torch.cat([br.layers[l_idx].wire_c + offs[b] for b, br in enumerate(self.branches)], dim=0)
            self.register_buffer(f"_flat_wa_{l_idx}", wa)
            self.register_buffer(f"_flat_wb_{l_idx}", wb)
            self.register_buffer(f"_flat_wc_{l_idx}", wc)

    def total_gates(self) -> int:
        return sum(layer.out_dim for br in self.branches for layer in br.layers)

    def max_votes_per_class(self) -> int:
        return self.num_branches * self.votes_per_class

    def forward(
        self,
        x: torch.Tensor,
        tau: float = 1.0,
        hard_ste: bool = False,
    ) -> torch.Tensor:
        h = x if self.direct_input else x[:, self._all_in_idx]
        for l_idx in range(self.depth):
            wa = getattr(self, f"_flat_wa_{l_idx}")
            wb = getattr(self, f"_flat_wb_{l_idx}")
            wc = getattr(self, f"_flat_wc_{l_idx}")
            a, b, c = h[:, wa], h[:, wb], h[:, wc]
            theta = torch.cat([br.layers[l_idx].theta for br in self.branches], dim=0)
            t_soft = torch.sigmoid(theta / tau)
            if hard_ste:
                t_hard = (theta > 0.0).to(t_soft.dtype)
                t = t_hard + (t_soft - t_soft.detach())
            else:
                t = t_soft
            t0, t1, t2, t3, t4, t5, t6, t7 = t.unbind(dim=-1)
            c00 = t0 + c * (t1 - t0)
            c01 = t2 + c * (t3 - t2)
            c10 = t4 + c * (t5 - t4)
            c11 = t6 + c * (t7 - t6)
            b0 = c00 + b * (c01 - c00)
            b1 = c10 + b * (c11 - c10)
            h = b0 + a * (b1 - b0)
        votes = h.view(x.shape[0], self.num_branches, self.num_classes, self.votes_per_class).sum(dim=(1, 3))
        return votes / self.group_temp

    @torch.no_grad()
    def forward_discrete_votes(self, x_bits: torch.Tensor) -> torch.Tensor:
        votes = torch.zeros(x_bits.shape[0], self.num_classes, dtype=torch.int32, device=x_bits.device)
        for br in self.branches:
            out = br.forward_discrete(x_bits)
            votes += out.view(x_bits.shape[0], self.num_classes, self.votes_per_class).sum(dim=-1).to(torch.int32)
        return votes

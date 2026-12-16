"""
SILICON-BFRAME v2: SiliconResNet32 - Deep 32-B-Frame Non-Linear Residual 2D CNN
Compiled 1-to-1 into Standard H.264 Annex B (0 residual coefficients).

Every single B-frame executes an exact ITU-T H.264 §8.4.2.3.2 weighted_bipred neuron:
  F_t[c,y,x] = Clip1_Y(((w0[c]*A[s0(c),y+dy0,x+dx0] + w1[c]*B[s1(c),y+dy1,x+dx1] + 16) >> 5) + o[c])
with log2_weight_denom = 4 (denom=32), w0,w1 in [-48, +48], o in [-128, +127].

Key silicon-native non-linear primitive (4 B-frames per stage):
  B_a = Clip1_Y(w0*S[0,0] + w1*S[dx,dy] + o)      -> directional difference / ReLU(a - b - tau)
  B_b = Clip1_Y(w0*S[0,0] + w1*B_a[0,0] + o)      -> exact min/max/bilateral clamping (e.g. a - ReLU(a-b) = min(a,b)!)
  B_c = Clip1_Y(w0*B_b[c] + w1*B_b[sib,dx2,dy2]+o)-> 2D spatial + cross-channel fusion
  B_d = Clip1_Y(w0*S[c]   + w1*B_c[mix] + o)      -> residual highway / gated replacement

8 stages x 4 B-frames = 32 B-frames total (1,152 learned INT8 params), max DPB = 4 frames!
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from h264_codec import (
    encode_sps,
    encode_pps,
    encode_idr_ipcm,
    encode_b_frame,
    sim_b_frame,
    RefEntry,
    BSliceSpec,
    MMCOOp,
)

C = 12


@dataclass
class BFrameOpSpec:
    name: str
    ref0_name: str
    ref1_name: str
    src_ch0: List[int]
    dx0: List[int]
    dy0: List[int]
    src_ch1: List[int]
    dx1: List[int]
    dy1: List[int]
    init_mode: str
    evict_after: List[str]


def build_resnet32_graph() -> List[BFrameOpSpec]:
    ops: List[BFrameOpSpec] = []

    rgb_of = [c // 4 for c in range(C)]  # 0..3->R(0), 4..7->G(1), 8..11->B(2)
    other1 = [(c // 4 + 1) % 3 for c in range(C)]
    self_ch = list(range(C))
    sib1 = [(c // 4) * 4 + (c + 1) % 4 for c in range(C)]
    sib2 = [(c // 4) * 4 + (c + 2) % 4 for c in range(C)]
    sib3 = [(c // 4) * 4 + (c + 3) % 4 for c in range(C)]
    xcol1 = [(c + 4) % C for c in range(C)]
    xcol2 = [(c + 8) % C for c in range(C)]

    # === Stage 0 (B1..B4): Silicon-Native Bilateral / Min-Max Impulse Rejection Stem ===
    # B1 (s0_a): Center vs 4 cardinal neighbors on F0 (can learn ReLU(x - nb) and ReLU(nb - x)!)
    s0a_dx1 = [[-1, 1, 0, 0][c % 4] for c in range(C)]
    s0a_dy1 = [[0, 0, -1, 1][c % 4] for c in range(C)]
    ops.append(BFrameOpSpec(
        "s0_a", "F0", "F0", rgb_of, [0]*C, [0]*C, rgb_of, s0a_dx1, s0a_dy1,
        init_mode="relu_diff", evict_after=[]
    ))
    # B2 (s0_b): F0 + s0_a -> exact min(x, nb) / max(x, nb) / soft-clamped pixel!
    ops.append(BFrameOpSpec(
        "s0_b", "F0", "s0_a", rgb_of, [0]*C, [0]*C, self_ch, [0]*C, [0]*C,
        init_mode="clamp_apply", evict_after=["s0_a"]
    ))
    # B3 (s0_c): Fuse pairs of clamped cardinal estimates across siblings + diagonal shift
    s0c_dx1 = [[1, -1, 0, 0][c % 4] for c in range(C)]
    s0c_dy1 = [[0, 0, 1, -1][c % 4] for c in range(C)]
    ops.append(BFrameOpSpec(
        "s0_c", "s0_b", "s0_b", self_ch, [0]*C, [0]*C, sib1, s0c_dx1, s0c_dy1,
        init_mode="avg_pair", evict_after=["s0_b"]
    ))
    # B4 (S1): Combine s0_c across opposite siblings (fuses all 4 cardinal directions!)
    ops.append(BFrameOpSpec(
        "S1", "s0_c", "s0_c", self_ch, [0]*C, [0]*C, sib2, [0]*C, [0]*C,
        init_mode="avg_pair", evict_after=["s0_c"]
    ))

    # === Stages 1..6 (B5..B28): 6 Deep Non-Linear Bilateral + Multi-Scale Spatial/Channel Stages ===
    stage_cfg = [
        # (r, dx_a, dy_a, dx_c, dy_c, mix_c, mix_d)
        (1, [-1, 1, 0, 0],   [0, 0, -1, 1],   [0, 0, 1, -1],   [1, -1, 0, 0],   sib1, sib2),
        (1, [-1, 1, -1, 1],  [-1, -1, 1, 1],  [1, -1, 0, 0],   [0, 0, 1, -1],   sib2, xcol1),
        (2, [-2, 2, 0, 0],   [0, 0, -2, 2],   [-1, 1, 0, 0],   [0, 0, -1, 1],   sib3, sib1),
        (1, [1, -1, 0, 0],   [0, 0, 1, -1],   [0, 0, 0, 0],    [0, 0, 0, 0],    xcol1, sib2),
        (2, [-2, 2, -1, 1],  [0, 0, -2, 2],   [0, 0, 0, 0],    [0, 0, 0, 0],    sib1, xcol2),
        (1, [-1, 1, 0, 0],   [0, 0, -1, 1],   [0, 0, 0, 0],    [0, 0, 0, 0],    sib3, sib1),
    ]
    for s_idx, (r, dxa, dya, dxc, dyc, mix_c, mix_d) in enumerate(stage_cfg, start=1):
        in_name = f"S{s_idx}"
        out_name = f"S{s_idx + 1}"
        # B_a: directional contrast S_s[0,0] vs S_s[dx,dy] (or vs F0 on Stage 4 to recover crisp uncorrupted details!)
        if s_idx == 4:
            ops.append(BFrameOpSpec(
                f"s{s_idx}_a", in_name, "F0",
                self_ch, [0]*C, [0]*C, rgb_of, [0]*C, [0]*C,
                init_mode="relu_diff", evict_after=[]
            ))
        else:
            ops.append(BFrameOpSpec(
                f"s{s_idx}_a", in_name, in_name,
                self_ch, [0]*C, [0]*C,
                self_ch, [dxa[c % 4] for c in range(C)], [dya[c % 4] for c in range(C)],
                init_mode="relu_diff", evict_after=[]
            ))
        # B_b: S_s + s_a -> exact non-linear shrinkage / min-max / bilateral step!
        ops.append(BFrameOpSpec(
            f"s{s_idx}_b", in_name, f"s{s_idx}_a",
            self_ch, [0]*C, [0]*C, self_ch, [0]*C, [0]*C,
            init_mode="clamp_apply", evict_after=[f"s{s_idx}_a"]
        ))
        # B_c: Cross-channel + spatial fusion of s_b
        ops.append(BFrameOpSpec(
            f"s{s_idx}_c", f"s{s_idx}_b", f"s{s_idx}_b",
            self_ch, [0]*C, [0]*C,
            mix_c, [dxc[c % 4] for c in range(C)], [dyc[c % 4] for c in range(C)],
            init_mode="avg_pair", evict_after=[f"s{s_idx}_b"]
        ))
        # B_d (S_{s+1}): Residual highway S_s + cross-mixed s_c
        ops.append(BFrameOpSpec(
            out_name, in_name, f"s{s_idx}_c",
            self_ch, [0]*C, [0]*C, mix_d, [0]*C, [0]*C,
            init_mode="res_blend", evict_after=[in_name, f"s{s_idx}_c"]
        ))

    # === Stage 7 (B29..B32): Full-Channel RGB Reconstruction & Sharpening Head ===
    h_ch0 = [0, 4, 8,  2, 6, 10,  0, 4, 8,  1, 5, 9]
    h_ch1 = [1, 5, 9,  3, 7, 11,  4, 8, 0,  5, 9, 1]
    ops.append(BFrameOpSpec(
        "h_a", "S7", "S7",
        h_ch0, [0]*C, [0]*C, h_ch1, [0]*C, [0]*C,
        init_mode="avg_pair", evict_after=[]
    ))
    # Detail-preserving diff against F0 (for clean pixels where |S7 - F0| is small!)
    ops.append(BFrameOpSpec(
        "h_b", "S7", "F0",
        [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11], [0]*C, [0]*C,
        [0, 1, 2, 0, 1, 2, 0, 1, 2,  0, 1, 2],  [0]*C, [0]*C,
        init_mode="relu_diff", evict_after=["S7"]
    ))
    ops.append(BFrameOpSpec(
        "h_c", "h_a", "h_a",
        [0, 1, 2, 6, 7, 8, 0, 1, 2, 3, 4, 5], [0]*C, [0]*C,
        [3, 4, 5, 9, 10, 11, 6, 7, 8, 9, 10, 11], [0]*C, [0]*C,
        init_mode="avg_pair", evict_after=["h_a"]
    ))
    # Final output RGB in Tiles 0 (R), 1 (G), 2 (B)
    ops.append(BFrameOpSpec(
        "OUT", "h_c", "h_b",
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [0]*C, [0]*C,
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [0]*C, [0]*C,
        init_mode="clamp_apply", evict_after=[]
    ))

    assert len(ops) == 32
    return ops


def _shift_gather_fast(feat: torch.Tensor, src_ch: List[int], dx: List[int], dy: List[int]) -> torch.Tensor:
    B, _, H, W = feat.shape
    if len(set(dx)) == 1 and len(set(dy)) == 1:
        g = feat[:, src_ch, :, :]
        sx, sy = dx[0], dy[0]
        if sx == 0 and sy == 0:
            return g
        padded = F.pad(g, (max(0, -sx), max(0, sx), max(0, -sy), max(0, sy)), mode="replicate")
        return padded[:, :, max(0, sy):max(0, sy)+H, max(0, sx):max(0, sx)+W]
    out = torch.empty((B, len(src_ch), H, W), device=feat.device, dtype=feat.dtype)
    groups: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for c_idx, (sc, sx, sy) in enumerate(zip(src_ch, dx, dy)):
        groups.setdefault((sx, sy), []).append((c_idx, sc))
    for (sx, sy), pairs in groups.items():
        dst_i = [p[0] for p in pairs]
        src_i = [p[1] for p in pairs]
        g = feat[:, src_i, :, :]
        if sx != 0 or sy != 0:
            padded = F.pad(g, (max(0, -sx), max(0, sx), max(0, -sy), max(0, sy)), mode="replicate")
            g = padded[:, :, max(0, sy):max(0, sy)+H, max(0, sx):max(0, sx)+W]
        out[:, dst_i, :, :] = g
    return out


class SiliconResNet32(nn.Module):
    def __init__(self):
        super().__init__()
        self.ops = build_resnet32_graph()
        self.n_ops = len(self.ops)
        self.w0 = nn.Parameter(torch.zeros(self.n_ops, C))
        self.w1 = nn.Parameter(torch.zeros(self.n_ops, C))
        self.o = nn.Parameter(torch.zeros(self.n_ops, C))

        with torch.no_grad():
            for idx, op in enumerate(self.ops):
                if op.init_mode == "relu_diff":
                    # Half channels learn ReLU(a - b - tau), half learn ReLU(b - a - tau)
                    for c in range(C):
                        if c % 2 == 0:
                            self.w0[idx, c], self.w1[idx, c], self.o[idx, c] = 32.0, -32.0, -8.0
                        else:
                            self.w0[idx, c], self.w1[idx, c], self.o[idx, c] = -32.0, 32.0, -8.0
                elif op.init_mode == "clamp_apply":
                    # Apply subtraction for even (min-like) and addition for odd (max-like)!
                    for c in range(C):
                        self.w0[idx, c] = 32.0
                        self.w1[idx, c] = -24.0 if (c % 2 == 0) else 24.0
                        self.o[idx, c] = 0.0
                elif op.init_mode == "avg_pair":
                    self.w0[idx].fill_(16.0)
                    self.w1[idx].fill_(16.0)
                    self.o[idx].zero_()
                elif op.init_mode == "res_blend":
                    self.w0[idx].fill_(16.0)
                    self.w1[idx].fill_(16.0)
                    self.o[idx].zero_()

    def forward(self, rgb_u8_float: torch.Tensor, quantize: bool = True, leaky: float = 0.01) -> torch.Tensor:
        B, _, H, W = rgb_u8_float.shape
        zeros = torch.zeros((B, C - 3, H, W), device=rgb_u8_float.device, dtype=rgb_u8_float.dtype)
        feats: Dict[str, torch.Tensor] = {"F0": torch.cat([rgb_u8_float, zeros], dim=1)}

        for idx, op in enumerate(self.ops):
            p0 = _shift_gather_fast(feats[op.ref0_name], op.src_ch0, op.dx0, op.dy0)
            p1 = _shift_gather_fast(feats[op.ref1_name], op.src_ch1, op.dx1, op.dy1)

            w0_c = torch.clamp(self.w0[idx], -48.0, 48.0)
            w1_c = torch.clamp(self.w1[idx], -48.0, 48.0)
            o_c = torch.clamp(self.o[idx], -128.0, 127.0)

            if not quantize:
                # Stage 1 smooth FP32 warm-start with exact same Clip1_Y [0, 255] & weight bounds!
                val_f = (p0 * w0_c.view(1, C, 1, 1) + p1 * w1_c.view(1, C, 1, 1)) / 32.0 + o_c.view(1, C, 1, 1)
                if leaky > 0.0:
                    val_p = torch.where(val_f < 0.0, leaky * val_f, torch.where(val_f > 255.0, 255.0 + leaky * (val_f - 255.0), val_f))
                    feats[op.name] = val_p + (torch.clamp(val_f, 0.0, 255.0) - val_p).detach()
                else:
                    feats[op.name] = torch.clamp(val_f, 0.0, 255.0)
            else:
                # Stage 2 exact ITU-T H.264 integer QAT with STE!
                w0_q = w0_c + (torch.round(w0_c) - w0_c).detach()
                w1_q = w1_c + (torch.round(w1_c) - w1_c).detach()
                o_q = o_c + (torch.round(o_c) - o_c).detach()
                val_f = (p0 * w0_q.view(1, C, 1, 1) + p1 * w1_q.view(1, C, 1, 1)) / 32.0 + o_q.view(1, C, 1, 1)

                with torch.no_grad():
                    acc = (
                        p0.to(torch.int32) * torch.round(w0_c).to(torch.int32).view(1, C, 1, 1)
                        + p1.to(torch.int32) * torch.round(w1_c).to(torch.int32).view(1, C, 1, 1)
                        + 16
                    )
                    exact = torch.clamp(torch.bitwise_right_shift(acc, 5) + torch.round(o_c).to(torch.int32).view(1, C, 1, 1), 0, 255).to(torch.float32)

                if leaky > 0.0:
                    val_p = torch.where(val_f < 0.0, leaky * val_f, torch.where(val_f > 255.0, 255.0 + leaky * (val_f - 255.0), val_f))
                else:
                    val_p = torch.clamp(val_f, 0.0, 255.0)
                feats[op.name] = val_p + (exact - val_p).detach()

            for ev in op.evict_after:
                if ev != "F0" and ev in feats:
                    del feats[ev]

        return feats["OUT"][:, :3, :, :]

    def export_int_params(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        with torch.no_grad():
            w0 = np.clip(np.round(self.w0.detach().cpu().numpy()), -48, 48).astype(np.int32)
            w1 = np.clip(np.round(self.w1.detach().cpu().numpy()), -48, 48).astype(np.int32)
            o = np.clip(np.round(self.o.detach().cpu().numpy()), -128, 127).astype(np.int32)
        return w0, w1, o


def pack_rgb_to_canvas(rgb_u8: np.ndarray, tile_h: int = 256, tile_w: int = 256, pad_px: int = 16) -> np.ndarray:
    assert rgb_u8.dtype == np.uint8 and rgb_u8.ndim == 3 and rgb_u8.shape[2] == 3
    if rgb_u8.shape[0] == tile_h - 2 * pad_px and rgb_u8.shape[1] == tile_w - 2 * pad_px:
        rgb_pad = np.pad(rgb_u8, ((pad_px, pad_px), (pad_px, pad_px), (0, 0)), mode="edge")
    else:
        assert rgb_u8.shape[0] == tile_h and rgb_u8.shape[1] == tile_w
        rgb_pad = rgb_u8
    canvas = np.zeros((2 * tile_h, 6 * tile_w), dtype=np.uint8)
    for c in range(3):
        ty, tx = c // 6, c % 6
        canvas[ty*tile_h:(ty+1)*tile_h, tx*tile_w:(tx+1)*tile_w] = rgb_pad[:, :, c]
    return canvas


def unpack_canvas_to_rgb(canvas: np.ndarray, tile_h: int = 256, tile_w: int = 256, crop_px: int = 16) -> np.ndarray:
    out = np.zeros((tile_h - 2*crop_px, tile_w - 2*crop_px, 3), dtype=np.uint8)
    for c in range(3):
        ty, tx = c // 6, c % 6
        tile = canvas[ty*tile_h:(ty+1)*tile_h, tx*tile_w:(tx+1)*tile_w]
        if crop_px > 0:
            tile = tile[crop_px:-crop_px, crop_px:-crop_px]
        out[:, :, c] = tile
    return out


def compile_resnet32_h264(model: SiliconResNet32, tile_h: int = 256, tile_w: int = 256) -> Tuple[bytes, bytes, List[dict]]:
    gx, gy = 6, 2
    W, H = gx * tile_w, gy * tile_h
    mb_w, mb_h = W // 16, H // 16
    n_mbs = mb_w * mb_h

    tile_id = np.zeros(n_mbs, dtype=np.int32)
    for my in range(mb_h):
        for mx in range(mb_w):
            tx = (mx * 16) // tile_w
            ty = (my * 16) // tile_h
            tile_id[my * mb_w + mx] = ty * gx + tx

    def make_mvs(src_ch: List[int], dx: List[int], dy: List[int]) -> np.ndarray:
        mv = np.zeros((n_mbs, 2), dtype=np.int32)
        for c in range(C):
            mask = (tile_id == c)
            dtx, dty = c % gx, c // gx
            stx, sty = src_ch[c] % gx, src_ch[c] // gx
            mv[mask] = [((stx - dtx) * tile_w + dx[c]) * 4, ((sty - dty) * tile_h + dy[c]) * 4]
        return mv

    w0_arr, w1_arr, o_arr = model.export_int_params()
    sps_pps = encode_sps(W, H, max_num_ref_frames=8) + encode_pps()
    static_b = bytearray()
    plan = []

    ref_loc: Dict[str, Tuple[bool, int]] = {"F0": (True, 0)}
    live_st = set()
    fn = 1
    poc = 2

    for idx, op in enumerate(model.ops):
        is_last = (idx == len(model.ops) - 1)
        r0_lt, r0_id = ref_loc[op.ref0_name]
        r1_lt, r1_id = ref_loc[op.ref1_name]

        l0_refs = [RefEntry(r0_lt, r0_id, int(w0_arr[idx, c]), int(o_arr[idx, c])) for c in range(C)]
        l1_refs = [RefEntry(r1_lt, r1_id, int(w1_arr[idx, c]), int(o_arr[idx, c])) for c in range(C)]
        sl = BSliceSpec(
            first_mb=0, num_mbs=n_mbs, log2_weight_denom=4,
            l0_refs=l0_refs, l1_refs=l1_refs,
            mb_modes=np.full(n_mbs, 3, dtype=np.int32),
            ref_idx_l0=tile_id.copy(), ref_idx_l1=tile_id.copy(),
            mv_l0=make_mvs(op.src_ch0, op.dx0, op.dy0),
            mv_l1=make_mvs(op.src_ch1, op.dx1, op.dy1),
        )

        evict_fns = []
        mmco_ops = None
        if not is_last and op.evict_after:
            mmco_ops = []
            for ename in op.evict_after:
                if ename in ref_loc and not ref_loc[ename][0]:
                    ef = ref_loc[ename][1]
                    if ef in live_st:
                        mmco_ops.append(MMCOOp(op=1, arg1=(fn - ef) - 1))
                        live_st.remove(ef)
                        evict_fns.append(ef)
            if not mmco_ops:
                mmco_ops = None

        nal_bytes = encode_b_frame(W, H, fn, poc, [sl], is_ref=(not is_last), mmco_ops=mmco_ops)
        static_b.extend(nal_bytes)
        if not is_last:
            ref_loc[op.name] = (False, fn)
            live_st.add(fn)
        plan.append({
            "tag": op.name, "frame_num": fn, "poc": poc,
            "is_ref": not is_last, "slice": sl, "evict": evict_fns, "bytes": len(nal_bytes),
        })
        fn += 1
        poc += 2

    return sps_pps, bytes(static_b), plan


def simulate_resnet32_plan(canvas0: np.ndarray, plan: List[dict]) -> np.ndarray:
    H, W = canvas0.shape
    st_dpb = {}
    lt_dpb = {0: canvas0}
    frames = [canvas0]
    for fp in plan:
        f = sim_b_frame(W, H, [fp["slice"]], st_dpb, lt_dpb)
        if fp["is_ref"]:
            st_dpb[fp["frame_num"]] = f
            for ef in fp["evict"]:
                st_dpb.pop(ef, None)
        frames.append(f)
    return np.stack(frames, axis=0)

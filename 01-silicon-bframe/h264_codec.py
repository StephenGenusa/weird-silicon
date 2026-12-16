"""
SILICON-BFRAME: Pure-Python ITU-T H.264 (AVC) Annex B Bitstream Compiler
and Exact Bit-Level Weighted Bi-Prediction Reference Simulator.

100% original MIT-licensed implementation.
Zero residual coefficients in all B-frames (coded_block_pattern = 0).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np


class BitWriter:
    def __init__(self) -> None:
        self._buf = bytearray()
        self._cur = 0
        self._nbits = 0

    def write_bit(self, bit: int) -> None:
        self._cur = (self._cur << 1) | (bit & 1)
        self._nbits += 1
        if self._nbits == 8:
            self._buf.append(self._cur)
            self._cur = 0
            self._nbits = 0

    def write_bits(self, val: int, n: int) -> None:
        for i in range(n - 1, -1, -1):
            self.write_bit((val >> i) & 1)

    def write_ue(self, val: int) -> None:
        assert val >= 0, f"ue(v) requires val >= 0, got {val}"
        code_num = val + 1
        k = code_num.bit_length() - 1
        if k > 0:
            self.write_bits(0, k)
        self.write_bits(code_num, k + 1)

    def write_se(self, val: int) -> None:
        if val == 0:
            code_num = 0
        elif val > 0:
            code_num = 2 * val - 1
        else:
            code_num = -2 * val
        self.write_ue(code_num)

    def write_te(self, val: int, max_val: int) -> None:
        assert 0 <= val <= max_val, f"te(v) out of range: {val} vs {max_val}"
        if max_val == 0:
            return
        elif max_val == 1:
            self.write_bit(1 - val)
        else:
            self.write_ue(val)

    def align_zero(self) -> None:
        while self._nbits != 0:
            self.write_bit(0)

    def write_bytes_aligned(self, data: bytes) -> None:
        assert self._nbits == 0, "Must be byte-aligned before write_bytes_aligned"
        self._buf.extend(data)

    def rbsp_trailing_bits(self) -> None:
        self.write_bit(1)
        self.align_zero()

    def get_bytes(self) -> bytes:
        assert self._nbits == 0, "BitWriter not byte-aligned"
        return bytes(self._buf)


def rbsp_to_ebsp(rbsp: bytes) -> bytes:
    out = bytearray()
    zeros = 0
    for b in rbsp:
        if zeros == 2 and b <= 3:
            out.append(3)
            zeros = 0
        out.append(b)
        if b == 0:
            zeros += 1
        else:
            zeros = 0
    return bytes(out)


def make_nal(nal_ref_idc: int, nal_unit_type: int, rbsp: bytes) -> bytes:
    header = ((nal_ref_idc & 3) << 5) | (nal_unit_type & 0x1F)
    return b"\x00\x00\x00\x01" + bytes([header]) + rbsp_to_ebsp(rbsp)


def encode_sps(
    width: int,
    height: int,
    max_num_ref_frames: int = 16,
    log2_max_frame_num_minus4: int = 4,
    log2_max_poc_lsb_minus4: int = 4,
    level_idc: int = 51,
) -> bytes:
    assert width % 16 == 0 and height % 16 == 0
    bw = BitWriter()
    bw.write_bits(77, 8)        # profile_idc = Main Profile
    bw.write_bits(0x40, 8)      # constraint_set1_flag = 1
    bw.write_bits(level_idc, 8) # level_idc = 5.1
    bw.write_ue(0)              # seq_parameter_set_id
    bw.write_ue(log2_max_frame_num_minus4)
    bw.write_ue(0)              # pic_order_cnt_type = 0
    bw.write_ue(log2_max_poc_lsb_minus4)
    bw.write_ue(max_num_ref_frames)
    bw.write_bit(0)             # gaps_in_frame_num_value_allowed_flag
    bw.write_ue(width // 16 - 1)
    bw.write_ue(height // 16 - 1)
    bw.write_bit(1)             # frame_mbs_only_flag = 1
    bw.write_bit(1)             # direct_8x8_inference_flag = 1
    bw.write_bit(0)             # frame_cropping_flag = 0
    # VUI parameters: full range 0..255, zero reorder frames
    bw.write_bit(1)             # vui_parameters_present_flag = 1
    bw.write_bit(0)             # aspect_ratio_info_present_flag
    bw.write_bit(0)             # overscan_info_present_flag
    bw.write_bit(1)             # video_signal_type_present_flag
    bw.write_bits(5, 3)         # video_format = unspecified
    bw.write_bit(1)             # video_full_range_flag = 1
    bw.write_bit(0)             # colour_description_present_flag
    bw.write_bit(0)             # chroma_loc_info_present_flag
    bw.write_bit(0)             # timing_info_present_flag
    bw.write_bit(0)             # nal_hrd_parameters_present_flag
    bw.write_bit(0)             # vcl_hrd_parameters_present_flag
    bw.write_bit(0)             # pic_struct_present_flag
    bw.write_bit(1)             # bitstream_restriction_flag = 1
    bw.write_bit(1)             # motion_vectors_over_pic_boundaries_flag = 1
    bw.write_ue(0)              # max_bytes_per_pic_denom
    bw.write_ue(0)              # max_bits_per_mb_denom
    bw.write_ue(13)             # log2_max_mv_length_horizontal
    bw.write_ue(11)             # log2_max_mv_length_vertical
    bw.write_ue(0)              # max_num_reorder_frames = 0
    bw.write_ue(max_num_ref_frames)  # max_dec_frame_buffering
    bw.rbsp_trailing_bits()
    return make_nal(3, 7, bw.get_bytes())


def encode_pps() -> bytes:
    bw = BitWriter()
    bw.write_ue(0)         # pic_parameter_set_id
    bw.write_ue(0)         # seq_parameter_set_id
    bw.write_bit(0)        # entropy_coding_mode_flag = 0 (CAVLC)
    bw.write_bit(0)        # bottom_field_pic_order_in_frame_present_flag
    bw.write_ue(0)         # num_slice_groups_minus1 = 0
    bw.write_ue(0)         # num_ref_idx_l0_default_active_minus1
    bw.write_ue(0)         # num_ref_idx_l1_default_active_minus1
    bw.write_bit(1)        # weighted_pred_flag = 1
    bw.write_bits(1, 2)    # weighted_bipred_idc = 1 (explicit!)
    bw.write_se(0)         # pic_init_qp_minus26
    bw.write_se(0)         # pic_init_qs_minus26
    bw.write_se(0)         # chroma_qp_index_offset
    bw.write_bit(1)        # deblocking_filter_control_present_flag = 1
    bw.write_bit(0)        # constrained_intra_pred_flag
    bw.write_bit(0)        # redundant_pic_cnt_present_flag
    bw.rbsp_trailing_bits()
    return make_nal(3, 8, bw.get_bytes())


def encode_idr_ipcm(
    y_plane: np.ndarray,
    u_plane: Optional[np.ndarray] = None,
    v_plane: Optional[np.ndarray] = None,
    idr_pic_id: int = 0,
    long_term_ref: bool = False,
    frame_num_bits: int = 8,
    poc_lsb_bits: int = 8,
) -> bytes:
    assert y_plane.dtype == np.uint8 and y_plane.ndim == 2
    h, w = y_plane.shape
    assert h % 16 == 0 and w % 16 == 0
    if u_plane is None:
        u_plane = np.full((h // 2, w // 2), 128, dtype=np.uint8)
    if v_plane is None:
        v_plane = np.full((h // 2, w // 2), 128, dtype=np.uint8)

    bw = BitWriter()
    bw.write_ue(0)                  # first_mb_in_slice
    bw.write_ue(7)                  # slice_type = I (all I)
    bw.write_ue(0)                  # pic_parameter_set_id
    bw.write_bits(0, frame_num_bits) # frame_num = 0
    bw.write_ue(idr_pic_id)         # idr_pic_id
    bw.write_bits(0, poc_lsb_bits)  # pic_order_cnt_lsb = 0
    # dec_ref_pic_marking for IDR
    bw.write_bit(0)                 # no_output_of_prior_pics_flag = 0
    bw.write_bit(1 if long_term_ref else 0)  # long_term_reference_flag
    bw.write_se(0)                  # slice_qp_delta
    bw.write_ue(1)                  # disable_deblocking_filter_idc = 1 (OFF!)

    mb_w = w // 16
    mb_h = h // 16
    for my in range(mb_h):
        for mx in range(mb_w):
            bw.write_ue(25)  # I_PCM in I-slice
            bw.align_zero()
            y_blk = y_plane[my*16:(my+1)*16, mx*16:(mx+1)*16].tobytes()
            u_blk = u_plane[my*8:(my+1)*8, mx*8:(mx+1)*8].tobytes()
            v_blk = v_plane[my*8:(my+1)*8, mx*8:(mx+1)*8].tobytes()
            bw.write_bytes_aligned(y_blk + u_blk + v_blk)

    bw.rbsp_trailing_bits()
    return make_nal(3, 5, bw.get_bytes())


@dataclass
class RefEntry:
    """One entry in RefPicList0 or RefPicList1 with explicit weight/offset."""
    is_long_term: bool
    ref_id: int       # frame_num if short-term, long_term_pic_num if long-term
    weight: int       # [-128, 127]
    offset: int       # [-128, 127]


@dataclass
class BSliceSpec:
    """Specification of a single B-slice (contiguous raster-scan MBs)."""
    first_mb: int
    num_mbs: int
    log2_weight_denom: int          # [0..7]
    l0_refs: List[RefEntry]
    l1_refs: List[RefEntry]
    # Per-MB arrays of length num_mbs:
    # mb_mode: 1 = B_L0_16x16, 2 = B_L1_16x16, 3 = B_Bi_16x16
    mb_modes: np.ndarray            # (num_mbs,) int32
    ref_idx_l0: np.ndarray          # (num_mbs,) int32
    ref_idx_l1: np.ndarray          # (num_mbs,) int32
    mv_l0: np.ndarray               # (num_mbs, 2) int32 in quarter-pel units (x, y)
    mv_l1: np.ndarray               # (num_mbs, 2) int32 in quarter-pel units (x, y)


@dataclass
class MMCOOp:
    """Explicit dec_ref_pic_marking MMCO operation."""
    op: int         # 1: unmark short-term, 2: unmark long-term, 3: short->long, 4: max_lt_idx+1, 6: curr->long
    arg1: int = 0
    arg2: int = 0


def _median3(a: int, b: int, c: int) -> int:
    return a + b + c - min(a, b, c) - max(a, b, c)


def _compute_mvp_16x16(
    mb_idx: int,
    first_mb: int,
    mb_w: int,
    cur_ref: int,
    refs: np.ndarray,
    mvs: np.ndarray,
) -> Tuple[int, int]:
    """Exact ITU-T H.264 §8.4.1.3.1 median MV predictor for 16x16 partition."""
    abs_mb = first_mb + mb_idx
    mx = abs_mb % mb_w
    my = abs_mb // mb_w

    def get_nb(nx: int, ny: int) -> Tuple[bool, int, int, int]:
        if nx < 0 or nx >= mb_w or ny < 0:
            return (False, -1, 0, 0)
        n_abs = ny * mb_w + nx
        if n_abs < first_mb or n_abs >= abs_mb:
            return (False, -1, 0, 0)
        n_rel = n_abs - first_mb
        r = int(refs[n_rel])
        if r < 0:
            # Neighbor does not use this list -> available, refIdx = -1, mv = (0,0)
            return (True, -1, 0, 0)
        return (True, r, int(mvs[n_rel, 0]), int(mvs[n_rel, 1]))

    avail_a, ref_a, ax, ay = get_nb(mx - 1, my)
    avail_b, ref_b, bx, by = get_nb(mx, my - 1)
    avail_c, ref_c, cx, cy = get_nb(mx + 1, my - 1)
    if not avail_c:
        avail_c, ref_c, cx, cy = get_nb(mx - 1, my - 1)

    if (not avail_b) and (not avail_c) and avail_a:
        return (ax, ay)

    matches = []
    if avail_a and ref_a == cur_ref:
        matches.append((ax, ay))
    if avail_b and ref_b == cur_ref:
        matches.append((bx, by))
    if avail_c and ref_c == cur_ref:
        matches.append((cx, cy))

    if len(matches) == 1:
        return matches[0]

    return (_median3(ax, bx, cx), _median3(ay, by, cy))


def _write_rplm(
    bw: BitWriter,
    refs: List[RefEntry],
    curr_frame_num: int,
    max_frame_num: int,
) -> None:
    bw.write_bit(1)  # ref_pic_list_modification_flag = 1
    pic_num_pred = curr_frame_num
    for entry in refs:
        if entry.is_long_term:
            bw.write_ue(2)  # long-term reference
            bw.write_ue(entry.ref_id)
        else:
            target = entry.ref_id % max_frame_num
            diff = (pic_num_pred - target) % max_frame_num
            if diff == 0:
                # Wrap by full MaxPicNum to alias the exact same short-term frame
                bw.write_ue(0)
                bw.write_ue(max_frame_num - 1)
            else:
                bw.write_ue(0)
                bw.write_ue(diff - 1)
            pic_num_pred = target
    bw.write_ue(3)  # end of RPLM


def encode_b_frame(
    width: int,
    height: int,
    frame_num: int,
    poc_lsb: int,
    slices: List[BSliceSpec],
    is_ref: bool = True,
    mmco_ops: Optional[List[MMCOOp]] = None,
    frame_num_bits: int = 8,
    poc_lsb_bits: int = 8,
) -> bytes:
    """Encode a complete B-frame (one or more slices) as Annex B NAL units."""
    mb_w = width // 16
    max_frame_num = 1 << frame_num_bits
    nal_ref_idc = 2 if is_ref else 0
    out = bytearray()

    for sl_idx, sl in enumerate(slices):
        bw = BitWriter()
        bw.write_ue(sl.first_mb)
        bw.write_ue(1)  # slice_type = B
        bw.write_ue(0)  # pic_parameter_set_id
        bw.write_bits(frame_num % max_frame_num, frame_num_bits)
        bw.write_bits(poc_lsb % (1 << poc_lsb_bits), poc_lsb_bits)
        bw.write_bit(1)  # direct_spatial_mv_pred_flag = 1

        # Override active ref list lengths
        bw.write_bit(1)  # num_ref_idx_active_override_flag = 1
        n_l0 = len(sl.l0_refs)
        n_l1 = len(sl.l1_refs)
        bw.write_ue(n_l0 - 1)
        bw.write_ue(n_l1 - 1)

        # ref_pic_list_modification
        _write_rplm(bw, sl.l0_refs, frame_num % max_frame_num, max_frame_num)
        _write_rplm(bw, sl.l1_refs, frame_num % max_frame_num, max_frame_num)

        # pred_weight_table (weighted_bipred_idc == 1)
        bw.write_ue(sl.log2_weight_denom)  # luma_log2_weight_denom
        bw.write_ue(0)                     # chroma_log2_weight_denom
        for e in sl.l0_refs:
            assert -128 <= e.weight <= 127 and -128 <= e.offset <= 127
            bw.write_bit(1)  # luma_weight_l0_flag
            bw.write_se(e.weight)
            bw.write_se(e.offset)
            bw.write_bit(0)  # chroma_weight_l0_flag = 0
        for e in sl.l1_refs:
            assert -128 <= e.weight <= 127 and -128 <= e.offset <= 127
            bw.write_bit(1)  # luma_weight_l1_flag
            bw.write_se(e.weight)
            bw.write_se(e.offset)
            bw.write_bit(0)  # chroma_weight_l1_flag = 0

        # dec_ref_pic_marking (only if nal_ref_idc != 0)
        if nal_ref_idc != 0:
            if mmco_ops and sl_idx == 0:
                # Note: H.264 requires identical dec_ref_pic_marking across all slices of a frame!
                pass
            if mmco_ops:
                bw.write_bit(1)  # adaptive_ref_pic_marking_mode_flag = 1
                for op in mmco_ops:
                    bw.write_ue(op.op)
                    if op.op in (1, 2, 4, 6):
                        bw.write_ue(op.arg1)
                    elif op.op == 3:
                        bw.write_ue(op.arg1)
                        bw.write_ue(op.arg2)
                bw.write_ue(0)   # end of MMCO
            else:
                bw.write_bit(0)  # sliding window

        bw.write_se(0)  # slice_qp_delta
        bw.write_ue(1)  # disable_deblocking_filter_idc = 1 (OFF!)

        # Track decoded refs/mvs for exact MVP computation
        dec_ref_l0 = np.full(sl.num_mbs, -1, dtype=np.int32)
        dec_ref_l1 = np.full(sl.num_mbs, -1, dtype=np.int32)
        dec_mv_l0 = np.zeros((sl.num_mbs, 2), dtype=np.int32)
        dec_mv_l1 = np.zeros((sl.num_mbs, 2), dtype=np.int32)

        for i in range(sl.num_mbs):
            mode = int(sl.mb_modes[i])
            assert mode in (1, 2, 3), f"Unsupported mb_mode {mode}"
            bw.write_ue(0)     # mb_skip_run = 0
            bw.write_ue(mode)  # 1=B_L0_16x16, 2=B_L1_16x16, 3=B_Bi_16x16

            use_l0 = mode in (1, 3)
            use_l1 = mode in (2, 3)

            r0 = int(sl.ref_idx_l0[i]) if use_l0 else -1
            r1 = int(sl.ref_idx_l1[i]) if use_l1 else -1

            if use_l0 and n_l0 > 1:
                bw.write_te(r0, n_l0 - 1)
            if use_l1 and n_l1 > 1:
                bw.write_te(r1, n_l1 - 1)

            if use_l0:
                mvp_x, mvp_y = _compute_mvp_16x16(i, sl.first_mb, mb_w, r0, dec_ref_l0, dec_mv_l0)
                tx, ty = int(sl.mv_l0[i, 0]), int(sl.mv_l0[i, 1])
                bw.write_se(tx - mvp_x)
                bw.write_se(ty - mvp_y)
                dec_ref_l0[i] = r0
                dec_mv_l0[i, 0] = tx
                dec_mv_l0[i, 1] = ty

            if use_l1:
                mvp_x, mvp_y = _compute_mvp_16x16(i, sl.first_mb, mb_w, r1, dec_ref_l1, dec_mv_l1)
                tx, ty = int(sl.mv_l1[i, 0]), int(sl.mv_l1[i, 1])
                bw.write_se(tx - mvp_x)
                bw.write_se(ty - mvp_y)
                dec_ref_l1[i] = r1
                dec_mv_l1[i, 0] = tx
                dec_mv_l1[i, 1] = ty

            # coded_block_pattern = 0 (Inter codeNum=0 -> ue(0) = 1 bit -> ZERO residual!)
            bw.write_ue(0)

        bw.rbsp_trailing_bits()
        out.extend(make_nal(nal_ref_idc, 1, bw.get_bytes()))

    return bytes(out)


def sim_b_frame(
    width: int,
    height: int,
    slices: List[BSliceSpec],
    short_term_dpb: dict,
    long_term_dpb: dict,
) -> np.ndarray:
    """
    Exact bit-accurate ITU-T H.264 §8.4.2.3.2 simulator for integer-pel B-frames.
    Returns uint8 array of shape (height, width).
    """
    out = np.zeros((height, width), dtype=np.uint8)
    mb_w = width // 16

    def fetch_ref(entry: RefEntry) -> np.ndarray:
        if entry.is_long_term:
            return long_term_dpb[entry.ref_id]
        return short_term_dpb[entry.ref_id]

    for sl in slices:
        log_wd = sl.log2_weight_denom
        for i in range(sl.num_mbs):
            abs_mb = sl.first_mb + i
            mx = abs_mb % mb_w
            my = abs_mb // mb_w
            y0, x0 = my * 16, mx * 16
            ys = np.arange(y0, y0 + 16, dtype=np.int32)[:, None]
            xs = np.arange(x0, x0 + 16, dtype=np.int32)[None, :]
            mode = int(sl.mb_modes[i])

            if mode == 3:
                e0 = sl.l0_refs[int(sl.ref_idx_l0[i])]
                e1 = sl.l1_refs[int(sl.ref_idx_l1[i])]
                assert sl.mv_l0[i, 0] % 4 == 0 and sl.mv_l0[i, 1] % 4 == 0
                assert sl.mv_l1[i, 0] % 4 == 0 and sl.mv_l1[i, 1] % 4 == 0
                dx0, dy0 = int(sl.mv_l0[i, 0]) // 4, int(sl.mv_l0[i, 1]) // 4
                dx1, dy1 = int(sl.mv_l1[i, 0]) // 4, int(sl.mv_l1[i, 1]) // 4
                p0 = fetch_ref(e0)[np.clip(ys + dy0, 0, height - 1), np.clip(xs + dx0, 0, width - 1)].astype(np.int32)
                p1 = fetch_ref(e1)[np.clip(ys + dy1, 0, height - 1), np.clip(xs + dx1, 0, width - 1)].astype(np.int32)
                # ITU-T H.264 Eq. (8-229)
                val = ((p0 * e0.weight + p1 * e1.weight + (1 << log_wd)) >> (log_wd + 1)) + ((e0.offset + e1.offset + 1) >> 1)
                out[y0:y0+16, x0:x0+16] = np.clip(val, 0, 255).astype(np.uint8)
            elif mode == 1:
                e0 = sl.l0_refs[int(sl.ref_idx_l0[i])]
                dx0, dy0 = int(sl.mv_l0[i, 0]) // 4, int(sl.mv_l0[i, 1]) // 4
                p0 = fetch_ref(e0)[np.clip(ys + dy0, 0, height - 1), np.clip(xs + dx0, 0, width - 1)].astype(np.int32)
                if log_wd >= 1:
                    val = ((p0 * e0.weight + (1 << (log_wd - 1))) >> log_wd) + e0.offset
                else:
                    val = p0 * e0.weight + e0.offset
                out[y0:y0+16, x0:x0+16] = np.clip(val, 0, 255).astype(np.uint8)
            elif mode == 2:
                e1 = sl.l1_refs[int(sl.ref_idx_l1[i])]
                dx1, dy1 = int(sl.mv_l1[i, 0]) // 4, int(sl.mv_l1[i, 1]) // 4
                p1 = fetch_ref(e1)[np.clip(ys + dy1, 0, height - 1), np.clip(xs + dx1, 0, width - 1)].astype(np.int32)
                if log_wd >= 1:
                    val = ((p1 * e1.weight + (1 << (log_wd - 1))) >> log_wd) + e1.offset
                else:
                    val = p1 * e1.weight + e1.offset
                out[y0:y0+16, x0:x0+16] = np.clip(val, 0, 255).astype(np.uint8)

    return out

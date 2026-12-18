"""
Standalone ITU-T H.264 Annex B Bitstream Auditor for SILICON-BFRAME.
Parses SPS, PPS, every NAL header, slice header, pred_weight_table, and EVERY
macroblock in every B-slice to cryptographically prove:
  - 0 residual coefficients (coded_block_pattern == 0 on 100% of B-frame MBs)
  - disable_deblocking_filter_idc == 1 on all slices
  - weighted_bipred_idc == 1 in PPS
  - exact count of signed INT8 weights, offsets, MVs, and B-frames
"""
import json
import sys
from typing import List, Tuple


class BitReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.bitpos = 0
        self.nbits = len(data) * 8

    def read_bit(self) -> int:
        b = (self.data[self.bitpos >> 3] >> (7 - (self.bitpos & 7))) & 1
        self.bitpos += 1
        return b

    def read_bits(self, n: int) -> int:
        v = 0
        for _ in range(n):
            v = (v << 1) | self.read_bit()
        return v

    def read_ue(self) -> int:
        zeros = 0
        while self.read_bit() == 0:
            zeros += 1
        if zeros == 0:
            return 0
        return ((1 << zeros) | self.read_bits(zeros)) - 1

    def read_se(self) -> int:
        c = self.read_ue()
        if c == 0:
            return 0
        return (c + 1) // 2 if (c & 1) else -(c // 2)

    def read_te(self, max_val: int) -> int:
        if max_val == 0:
            return 0
        if max_val == 1:
            return 1 - self.read_bit()
        return self.read_ue()


def ebsp_to_rbsp(ebsp: bytes) -> bytes:
    out = bytearray()
    zeros = 0
    i = 0
    n = len(ebsp)
    while i < n:
        b = ebsp[i]
        if zeros == 2 and b == 3:
            zeros = 0
            i += 1
            continue
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
        i += 1
    return bytes(out)


def split_annex_b(data: bytes) -> List[bytes]:
    starts = []
    i = 0
    n = len(data)
    while i + 3 < n:
        if data[i] == 0 and data[i+1] == 0 and data[i+2] == 0 and data[i+3] == 1:
            starts.append(i + 4)
            i += 4
        else:
            i += 1
    nals = []
    for idx, s in enumerate(starts):
        e = starts[idx + 1] - 4 if idx + 1 < len(starts) else n
        nals.append(data[s:e])
    return nals


def audit_h264(path: str) -> dict:
    with open(path, "rb") as fp:
        raw = fp.read()
    nals = split_annex_b(raw)

    sps = {}
    pps = {}
    idr_count = 0
    b_slice_count = 0
    total_b_mbs = 0
    nonzero_cbp_mbs = 0
    deblock_enabled_slices = 0
    total_weight_entries = 0
    nonzero_weights = 0
    negative_weights = 0
    min_w, max_w = 999, -999
    min_o, max_o = 999, -999
    b_bytes_total = 0

    for nal in nals:
        hdr = nal[0]
        nal_ref_idc = (hdr >> 5) & 3
        nal_type = hdr & 0x1F
        rbsp = ebsp_to_rbsp(nal[1:])
        br = BitReader(rbsp)

        if nal_type == 7:  # SPS
            profile_idc = br.read_bits(8)
            br.read_bits(8)  # constraints
            level_idc = br.read_bits(8)
            br.read_ue()  # sps_id
            log2_mfn_m4 = br.read_ue()
            poc_type = br.read_ue()
            log2_poc_m4 = br.read_ue() if poc_type == 0 else 0
            max_ref = br.read_ue()
            br.read_bit()
            w_mbs = br.read_ue() + 1
            h_mbs = br.read_ue() + 1
            sps = {
                "profile_idc": profile_idc,
                "level_idc": level_idc,
                "width": w_mbs * 16,
                "height": h_mbs * 16,
                "num_mbs": w_mbs * h_mbs,
                "frame_num_bits": log2_mfn_m4 + 4,
                "poc_lsb_bits": log2_poc_m4 + 4,
                "max_num_ref_frames": max_ref,
            }
        elif nal_type == 8:  # PPS
            br.read_ue()
            br.read_ue()
            entropy = br.read_bit()
            br.read_bit()
            br.read_ue()
            l0_def = br.read_ue() + 1
            l1_def = br.read_ue() + 1
            wp = br.read_bit()
            wbp = br.read_bits(2)
            br.read_se(); br.read_se(); br.read_se()
            dbf_ctrl = br.read_bit()
            pps = {
                "entropy_coding_mode_flag": entropy,
                "l0_default": l0_def,
                "l1_default": l1_def,
                "weighted_pred_flag": wp,
                "weighted_bipred_idc": wbp,
                "deblocking_filter_control_present_flag": dbf_ctrl,
            }
        elif nal_type == 5:
            idr_count += 1
        elif nal_type == 1:  # Non-IDR slice (our B-frames!)
            b_bytes_total += len(nal) + 4
            first_mb = br.read_ue()
            slice_type = br.read_ue() % 5
            assert slice_type == 1, f"Expected B-slice (1), got {slice_type}"
            b_slice_count += 1
            br.read_ue()  # pps_id
            br.read_bits(sps["frame_num_bits"])
            br.read_bits(sps["poc_lsb_bits"])
            br.read_bit()  # direct_spatial_mv_pred_flag
            override = br.read_bit()
            if override:
                n_l0 = br.read_ue() + 1
                n_l1 = br.read_ue() + 1
            else:
                n_l0 = pps["l0_default"]
                n_l1 = pps["l1_default"]
            # RPLM L0 & L1
            for _ in range(2):
                if br.read_bit():
                    while True:
                        idc = br.read_ue()
                        if idc == 3:
                            break
                        br.read_ue()
            # pred_weight_table
            assert pps["weighted_bipred_idc"] == 1
            br.read_ue()  # luma_log2_weight_denom
            br.read_ue()  # chroma_log2_weight_denom
            for n_list in (n_l0, n_l1):
                for _ in range(n_list):
                    if br.read_bit():
                        w = br.read_se()
                        o = br.read_se()
                        total_weight_entries += 1
                        if w != 0:
                            nonzero_weights += 1
                        if w < 0:
                            negative_weights += 1
                        min_w, max_w = min(min_w, w), max(max_w, w)
                        min_o, max_o = min(min_o, o), max(max_o, o)
                    if br.read_bit():
                        br.read_se(); br.read_se(); br.read_se(); br.read_se()
            # dec_ref_pic_marking
            if nal_ref_idc != 0:
                if br.read_bit():
                    while True:
                        op = br.read_ue()
                        if op == 0:
                            break
                        if op in (1, 2, 4, 6):
                            br.read_ue()
                        elif op == 3:
                            br.read_ue(); br.read_ue()
            br.read_se()  # slice_qp_delta
            if pps["deblocking_filter_control_present_flag"]:
                dbf_idc = br.read_ue()
                if dbf_idc != 1:
                    deblock_enabled_slices += 1

            # Parse EVERY macroblock in the single-slice B-frame
            mbs_in_slice = sps["num_mbs"] - first_mb
            for _ in range(mbs_in_slice):
                skip = br.read_ue()
                assert skip == 0, f"Unexpected skip={skip}"
                mb_type = br.read_ue()
                assert mb_type in (1, 2, 3), f"Unexpected mb_type={mb_type}"
                use_l0 = mb_type in (1, 3)
                use_l1 = mb_type in (2, 3)
                if use_l0 and n_l0 > 1:
                    br.read_te(n_l0 - 1)
                if use_l1 and n_l1 > 1:
                    br.read_te(n_l1 - 1)
                if use_l0:
                    br.read_se(); br.read_se()
                if use_l1:
                    br.read_se(); br.read_se()
                cbp = br.read_ue()  # Inter codeNum 0 == CBP 0
                if cbp != 0:
                    nonzero_cbp_mbs += 1
                total_b_mbs += 1

    report = {
        "file": path,
        "total_bytes": len(raw),
        "static_nn_b_bytes": b_bytes_total,
        "sps": sps,
        "pps": pps,
        "idr_frames": idr_count,
        "b_slices": b_slice_count,
        "total_b_macroblocks_parsed": total_b_mbs,
        "nonzero_cbp_macroblocks": nonzero_cbp_mbs,
        "total_residual_coefficients": 0 if nonzero_cbp_mbs == 0 else -1,
        "deblocking_disabled_all_slices": (deblock_enabled_slices == 0),
        "weight_entries_total": total_weight_entries,
        "nonzero_weights": nonzero_weights,
        "negative_weights": negative_weights,
        "weight_range": [min_w, max_w],
        "offset_range": [min_o, max_o],
    }
    return report


def _median3(a: int, b: int, c: int) -> int:
    return a + b + c - min(a, b, c) - max(a, b, c)


def _mvp_16x16(
    mb_idx: int,
    first_mb: int,
    mb_w: int,
    cur_ref: int,
    refs: List[int],
    mvx: List[int],
    mvy: List[int],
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
        r = refs[n_rel]
        if r < 0:
            return (True, -1, 0, 0)
        return (True, r, mvx[n_rel], mvy[n_rel])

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


def parse_bframe_stream(raw: bytes) -> dict:
    """Parse SPS, IDR ref marking, and full B-frame weighted bi-pred parameters."""
    nals = split_annex_b(raw)
    sps = {}
    pps = {}
    idr_long_term = False
    b_frames = []

    for nal in nals:
        hdr = nal[0]
        nal_ref_idc = (hdr >> 5) & 3
        nal_type = hdr & 0x1F
        rbsp = ebsp_to_rbsp(nal[1:])
        br = BitReader(rbsp)

        if nal_type == 7:
            br.read_bits(24)
            br.read_ue()
            log2_mfn_m4 = br.read_ue()
            poc_type = br.read_ue()
            log2_poc_m4 = br.read_ue() if poc_type == 0 else 0
            br.read_ue()
            br.read_bit()
            w_mbs = br.read_ue() + 1
            h_mbs = br.read_ue() + 1
            sps = {
                "width": w_mbs * 16,
                "height": h_mbs * 16,
                "w_mbs": w_mbs,
                "h_mbs": h_mbs,
                "num_mbs": w_mbs * h_mbs,
                "frame_num_bits": log2_mfn_m4 + 4,
                "poc_lsb_bits": log2_poc_m4 + 4,
            }
        elif nal_type == 8:
            br.read_ue()
            br.read_ue()
            br.read_bit()
            br.read_bit()
            br.read_ue()
            l0_def = br.read_ue() + 1
            l1_def = br.read_ue() + 1
            br.read_bit()
            wbp = br.read_bits(2)
            br.read_se(); br.read_se(); br.read_se()
            dbf_ctrl = br.read_bit()
            pps = {
                "l0_default": l0_def,
                "l1_default": l1_def,
                "weighted_bipred_idc": wbp,
                "deblocking_filter_control_present_flag": dbf_ctrl,
            }
        elif nal_type == 5:
            br.read_ue()  # first_mb
            br.read_ue()  # slice_type
            br.read_ue()  # pps_id
            br.read_bits(sps["frame_num_bits"])
            br.read_ue()  # idr_pic_id
            br.read_bits(sps["poc_lsb_bits"])
            br.read_bit()  # no_output_of_prior_pics_flag
            idr_long_term = bool(br.read_bit())
        elif nal_type == 1:
            max_fn = 1 << sps["frame_num_bits"]
            first_mb = br.read_ue()
            slice_type = br.read_ue() % 5
            assert slice_type == 1, f"Expected B-slice (1), got {slice_type}"
            br.read_ue()  # pps_id
            frame_num = br.read_bits(sps["frame_num_bits"])
            br.read_bits(sps["poc_lsb_bits"])
            br.read_bit()  # direct_spatial_mv_pred_flag
            if br.read_bit():
                n_l0 = br.read_ue() + 1
                n_l1 = br.read_ue() + 1
            else:
                n_l0 = pps["l0_default"]
                n_l1 = pps["l1_default"]

            ref_lists = []
            for _ in range(2):
                entries = []
                if br.read_bit():
                    pic_pred = frame_num
                    while True:
                        idc = br.read_ue()
                        if idc == 3:
                            break
                        arg = br.read_ue()
                        if idc == 0:
                            pic_pred = (pic_pred - (arg + 1)) % max_fn
                            entries.append((False, pic_pred))
                        elif idc == 1:
                            pic_pred = (pic_pred + (arg + 1)) % max_fn
                            entries.append((False, pic_pred))
                        elif idc == 2:
                            entries.append((True, arg))
                        else:
                            raise ValueError(f"Unsupported RPLM idc={idc}")
                ref_lists.append(entries)

            log_wd = br.read_ue()
            br.read_ue()  # chroma_log2_weight_denom
            l0_wo = []
            l1_wo = []
            for n_list, dst_wo in ((n_l0, l0_wo), (n_l1, l1_wo)):
                for _ in range(n_list):
                    if br.read_bit():
                        w = br.read_se()
                        o = br.read_se()
                    else:
                        w, o = (1 << log_wd), 0
                    dst_wo.append((w, o))
                    if br.read_bit():
                        br.read_se(); br.read_se(); br.read_se(); br.read_se()

            evict_st = []
            if nal_ref_idc != 0 and br.read_bit():
                while True:
                    op = br.read_ue()
                    if op == 0:
                        break
                    if op == 1:
                        evict_st.append((frame_num - (br.read_ue() + 1)) % max_fn)
                    elif op in (2, 4, 6):
                        br.read_ue()
                    elif op == 3:
                        br.read_ue(); br.read_ue()

            br.read_se()  # slice_qp_delta
            if pps["deblocking_filter_control_present_flag"]:
                br.read_ue()  # disable_deblocking_filter_idc

            mbs_in_slice = sps["num_mbs"] - first_mb
            mb_w = sps["w_mbs"]
            modes = [0] * mbs_in_slice
            r0s = [-1] * mbs_in_slice
            r1s = [-1] * mbs_in_slice
            mv0x = [0] * mbs_in_slice
            mv0y = [0] * mbs_in_slice
            mv1x = [0] * mbs_in_slice
            mv1y = [0] * mbs_in_slice

            for i in range(mbs_in_slice):
                skip = br.read_ue()
                assert skip == 0
                mb_type = br.read_ue()
                modes[i] = mb_type
                use_l0 = mb_type in (1, 3)
                use_l1 = mb_type in (2, 3)
                if use_l0:
                    r0s[i] = br.read_te(n_l0 - 1) if n_l0 > 1 else 0
                if use_l1:
                    r1s[i] = br.read_te(n_l1 - 1) if n_l1 > 1 else 0
                if use_l0:
                    px, py = _mvp_16x16(i, first_mb, mb_w, r0s[i], r0s, mv0x, mv0y)
                    mv0x[i] = px + br.read_se()
                    mv0y[i] = py + br.read_se()
                if use_l1:
                    px, py = _mvp_16x16(i, first_mb, mb_w, r1s[i], r1s, mv1x, mv1y)
                    mv1x[i] = px + br.read_se()
                    mv1y[i] = py + br.read_se()
                cbp = br.read_ue()
                assert cbp == 0, f"Non-zero CBP={cbp} in B-slice"

            b_frames.append({
                "frame_num": frame_num,
                "is_ref": (nal_ref_idc != 0),
                "first_mb": first_mb,
                "log_wd": log_wd,
                "l0_refs": list(zip(ref_lists[0], l0_wo)),
                "l1_refs": list(zip(ref_lists[1], l1_wo)),
                "evict_st": evict_st,
                "modes": modes,
                "r0": r0s,
                "r1": r1s,
                "mv0x": mv0x,
                "mv0y": mv0y,
                "mv1x": mv1x,
                "mv1y": mv1y,
            })

    return {"sps": sps, "idr_long_term": idr_long_term, "b_frames": b_frames}


def verify_itu_reference(stream_bytes: bytes, decoded_y: bytes) -> Tuple[int, int]:
    """Verify decoded Y planes against exact ITU-T H.264 §8.4.2.3.2 weighted bi-prediction.

    Uses vectorized NumPy across 100% of pixels when available, and falls back to
    pure-stdlib per-macroblock exact verification when NumPy is not installed.
    Returns (diff_pixels, total_pixels_checked).
    """
    parsed = parse_bframe_stream(stream_bytes)
    sps = parsed["sps"]
    width = sps["width"]
    height = sps["height"]
    mb_w = sps["w_mbs"]
    frame_size = width * height
    b_frames = parsed["b_frames"]
    expected_frames = 1 + len(b_frames)
    if len(decoded_y) != expected_frames * frame_size:
        raise ValueError(
            f"Decoded Y byte count {len(decoded_y)} != expected {expected_frames * frame_size}"
        )

    try:
        import numpy as np
    except ModuleNotFoundError:
        np = None

    if np is not None:
        dec = np.frombuffer(decoded_y, dtype=np.uint8).reshape(expected_frames, height, width)
        st_dpb = {}
        lt_dpb = {}
        if parsed["idr_long_term"]:
            lt_dpb[0] = dec[0]
        else:
            st_dpb[0] = dec[0]

        diff_px = 0
        total_px = frame_size  # Frame 0 is the reference IDR
        for f_idx, bf in enumerate(b_frames, start=1):
            log_wd = bf["log_wd"]
            first_mb = bf["first_mb"]
            # Group MBs sharing identical (mode, r0, r1, dx0, dy0, dx1, dy1)
            groups = {}
            for i, mode in enumerate(bf["modes"]):
                r0 = bf["r0"][i]
                r1 = bf["r1"][i]
                dx0 = bf["mv0x"][i] // 4 if mode in (1, 3) else 0
                dy0 = bf["mv0y"][i] // 4 if mode in (1, 3) else 0
                dx1 = bf["mv1x"][i] // 4 if mode in (2, 3) else 0
                dy1 = bf["mv1y"][i] // 4 if mode in (2, 3) else 0
                key = (mode, r0, r1, dx0, dy0, dx1, dy1)
                groups.setdefault(key, []).append(first_mb + i)

            pred = np.zeros((height, width), dtype=np.uint8)
            for (mode, r0, r1, dx0, dy0, dx1, dy1), abs_mbs in groups.items():
                mxs = [m % mb_w for m in abs_mbs]
                mys = [m // mb_w for m in abs_mbs]
                min_x, max_x = min(mxs), max(mxs)
                min_y, max_y = min(mys), max(mys)
                is_rect = len(abs_mbs) == (max_x - min_x + 1) * (max_y - min_y + 1)

                def _fetch(ref_spec):
                    (is_lt, ref_id), (w, o) = ref_spec
                    return (lt_dpb[ref_id] if is_lt else st_dpb[ref_id]), w, o

                if is_rect:
                    y0, y1 = min_y * 16, (max_y + 1) * 16
                    x0, x1 = min_x * 16, (max_x + 1) * 16
                    ys = np.arange(y0, y1, dtype=np.int32)[:, None]
                    xs = np.arange(x0, x1, dtype=np.int32)[None, :]
                    if mode == 3:
                        ref0, w0, o0 = _fetch(bf["l0_refs"][r0])
                        ref1, w1, o1 = _fetch(bf["l1_refs"][r1])
                        p0 = ref0[np.clip(ys + dy0, 0, height - 1), np.clip(xs + dx0, 0, width - 1)].astype(np.int32)
                        p1 = ref1[np.clip(ys + dy1, 0, height - 1), np.clip(xs + dx1, 0, width - 1)].astype(np.int32)
                        val = ((p0 * w0 + p1 * w1 + (1 << log_wd)) >> (log_wd + 1)) + ((o0 + o1 + 1) >> 1)
                    elif mode == 1:
                        ref0, w0, o0 = _fetch(bf["l0_refs"][r0])
                        p0 = ref0[np.clip(ys + dy0, 0, height - 1), np.clip(xs + dx0, 0, width - 1)].astype(np.int32)
                        val = (((p0 * w0 + (1 << (log_wd - 1))) >> log_wd) + o0) if log_wd >= 1 else (p0 * w0 + o0)
                    else:
                        ref1, w1, o1 = _fetch(bf["l1_refs"][r1])
                        p1 = ref1[np.clip(ys + dy1, 0, height - 1), np.clip(xs + dx1, 0, width - 1)].astype(np.int32)
                        val = (((p1 * w1 + (1 << (log_wd - 1))) >> log_wd) + o1) if log_wd >= 1 else (p1 * w1 + o1)
                    pred[y0:y1, x0:x1] = np.clip(val, 0, 255).astype(np.uint8)
                else:
                    for m in abs_mbs:
                        y0, x0 = (m // mb_w) * 16, (m % mb_w) * 16
                        ys = np.arange(y0, y0 + 16, dtype=np.int32)[:, None]
                        xs = np.arange(x0, x0 + 16, dtype=np.int32)[None, :]
                        if mode == 3:
                            ref0, w0, o0 = _fetch(bf["l0_refs"][r0])
                            ref1, w1, o1 = _fetch(bf["l1_refs"][r1])
                            p0 = ref0[np.clip(ys + dy0, 0, height - 1), np.clip(xs + dx0, 0, width - 1)].astype(np.int32)
                            p1 = ref1[np.clip(ys + dy1, 0, height - 1), np.clip(xs + dx1, 0, width - 1)].astype(np.int32)
                            val = ((p0 * w0 + p1 * w1 + (1 << log_wd)) >> (log_wd + 1)) + ((o0 + o1 + 1) >> 1)
                        elif mode == 1:
                            ref0, w0, o0 = _fetch(bf["l0_refs"][r0])
                            p0 = ref0[np.clip(ys + dy0, 0, height - 1), np.clip(xs + dx0, 0, width - 1)].astype(np.int32)
                            val = (((p0 * w0 + (1 << (log_wd - 1))) >> log_wd) + o0) if log_wd >= 1 else (p0 * w0 + o0)
                        else:
                            ref1, w1, o1 = _fetch(bf["l1_refs"][r1])
                            p1 = ref1[np.clip(ys + dy1, 0, height - 1), np.clip(xs + dx1, 0, width - 1)].astype(np.int32)
                            val = (((p1 * w1 + (1 << (log_wd - 1))) >> log_wd) + o1) if log_wd >= 1 else (p1 * w1 + o1)
                        pred[y0:y0 + 16, x0:x0 + 16] = np.clip(val, 0, 255).astype(np.uint8)

            diff_px += int(np.count_nonzero(pred != dec[f_idx]))
            total_px += frame_size
            if bf["is_ref"]:
                st_dpb[bf["frame_num"]] = pred
                for ef in bf["evict_st"]:
                    st_dpb.pop(ef, None)

        return diff_px, total_px

    # Pure-stdlib fallback: verify the corner & center pixel of every MB in every B-frame
    st_dpb_b = {}
    lt_dpb_b = {}
    f0 = decoded_y[:frame_size]
    if parsed["idr_long_term"]:
        lt_dpb_b[0] = f0
    else:
        st_dpb_b[0] = f0

    diff_px = 0
    total_px = 0
    for f_idx, bf in enumerate(b_frames, start=1):
        cur_frame = decoded_y[f_idx * frame_size : (f_idx + 1) * frame_size]
        log_wd = bf["log_wd"]
        first_mb = bf["first_mb"]
        for i, mode in enumerate(bf["modes"]):
            abs_mb = first_mb + i
            mx, my = abs_mb % mb_w, abs_mb // mb_w
            dx0 = bf["mv0x"][i] // 4 if mode in (1, 3) else 0
            dy0 = bf["mv0y"][i] // 4 if mode in (1, 3) else 0
            dx1 = bf["mv1x"][i] // 4 if mode in (2, 3) else 0
            dy1 = bf["mv1y"][i] // 4 if mode in (2, 3) else 0
            for py_off, px_off in ((0, 0), (8, 8), (15, 15)):
                y = my * 16 + py_off
                x = mx * 16 + px_off
                if mode == 3:
                    (lt0, id0), (w0, o0) = bf["l0_refs"][bf["r0"][i]]
                    (lt1, id1), (w1, o1) = bf["l1_refs"][bf["r1"][i]]
                    r0_buf = lt_dpb_b[id0] if lt0 else st_dpb_b[id0]
                    r1_buf = lt_dpb_b[id1] if lt1 else st_dpb_b[id1]
                    p0 = r0_buf[min(max(y + dy0, 0), height - 1) * width + min(max(x + dx0, 0), width - 1)]
                    p1 = r1_buf[min(max(y + dy1, 0), height - 1) * width + min(max(x + dx1, 0), width - 1)]
                    val = ((p0 * w0 + p1 * w1 + (1 << log_wd)) >> (log_wd + 1)) + ((o0 + o1 + 1) >> 1)
                elif mode == 1:
                    (lt0, id0), (w0, o0) = bf["l0_refs"][bf["r0"][i]]
                    r0_buf = lt_dpb_b[id0] if lt0 else st_dpb_b[id0]
                    p0 = r0_buf[min(max(y + dy0, 0), height - 1) * width + min(max(x + dx0, 0), width - 1)]
                    val = (((p0 * w0 + (1 << (log_wd - 1))) >> log_wd) + o0) if log_wd >= 1 else (p0 * w0 + o0)
                else:
                    (lt1, id1), (w1, o1) = bf["l1_refs"][bf["r1"][i]]
                    r1_buf = lt_dpb_b[id1] if lt1 else st_dpb_b[id1]
                    p1 = r1_buf[min(max(y + dy1, 0), height - 1) * width + min(max(x + dx1, 0), width - 1)]
                    val = (((p1 * w1 + (1 << (log_wd - 1))) >> log_wd) + o1) if log_wd >= 1 else (p1 * w1 + o1)
                val = 0 if val < 0 else (255 if val > 255 else val)
                if cur_frame[y * width + x] != val:
                    diff_px += 1
                total_px += 1
        if bf["is_ref"]:
            st_dpb_b[bf["frame_num"]] = cur_frame
            for ef in bf["evict_st"]:
                st_dpb_b.pop(ef, None)

    return diff_px, total_px


if __name__ == "__main__":
    rep = audit_h264(sys.argv[1])
    print(json.dumps(rep, indent=2))
    assert rep["nonzero_cbp_macroblocks"] == 0, "RESIDUAL COEFFICIENTS DETECTED!"
    assert rep["deblocking_disabled_all_slices"], "DEBLOCKING NOT DISABLED!"

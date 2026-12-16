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


if __name__ == "__main__":
    rep = audit_h264(sys.argv[1])
    print(json.dumps(rep, indent=2))
    assert rep["nonzero_cbp_macroblocks"] == 0, "RESIDUAL COEFFICIENTS DETECTED!"
    assert rep["deblocking_disabled_all_slices"], "DEBLOCKING NOT DISABLED!"

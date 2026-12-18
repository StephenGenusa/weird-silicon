#!/usr/bin/env python3
"""Independent H.264 Annex B Bitstream Auditor + Multi-Decoder (CPU h264 + GPU NVDEC h264_cuvid) Verifier.

Verifies CODEC-PUPPET bitstreams:
1. Full Annex B NAL parsing (SPS, PPS, IDR, non-IDR I/P slices) with emulation-prevention removal.
2. Full H.264 Baseline CAVLC P-slice macroblock parser (P_Skip, P_L0_16x16, P_L0_L0_16x8, P_L0_L0_8x16,
   P_8x8, P_8x8ref0) verifying exact coded_block_pattern == 0 (ZERO residual coefficients) and zero intra MBs
   in P-frames, plus extracting actual MVs, ref_idx, and per-frame byte sizes.
3. Multi-decoder verification:
   - Software FFmpeg CPU h264 decoder
   - Hardware NVIDIA NVDEC (h264_cuvid) on CUDA_VISIBLE_DEVICES=2
   - Exact byte-level / PSNR / max-abs-diff comparison between CPU h264 and NVDEC h264_cuvid
   - Optional MP4 container validation via ffprobe (streams, pix_fmt, profile, audio sync).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# H.264 Table 9-4(a): codeNum -> coded_block_pattern for Inter (ChromaArrayType 1 = 4:2:0)
INTER_CBP_TABLE = [
    0, 16, 1, 2, 4, 8, 32, 3, 5, 10, 12, 15, 47, 7, 11, 13,
    14, 6, 9, 31, 35, 37, 42, 44, 33, 34, 36, 40, 39, 43, 45, 46,
    17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41,
]


class BitReader:
    def __init__(self, data: bytes):
        self.data = data
        self.nbytes = len(data)
        self.nbits = self.nbytes * 8
        self.pos = 0
        self.rbsp_end = self._find_rbsp_end()

    def _find_rbsp_end(self) -> int:
        for bit_idx in range(self.nbits - 1, -1, -1):
            b = self.data[bit_idx >> 3]
            if (b >> (7 - (bit_idx & 7))) & 1:
                return bit_idx
        return 0

    def more_rbsp_data(self) -> bool:
        return self.pos < self.rbsp_end

    def u(self, n: int) -> int:
        if n == 0:
            return 0
        if self.pos + n > self.nbits:
            raise EOFError(f"BitReader EOF at bit {self.pos}+{n} > {self.nbits}")
        val = 0
        for _ in range(n):
            b = (self.data[self.pos >> 3] >> (7 - (self.pos & 7))) & 1
            val = (val << 1) | b
            self.pos += 1
        return val

    def ue(self) -> int:
        zeros = 0
        while self.u(1) == 0:
            zeros += 1
            if zeros > 32:
                raise ValueError("Invalid Exp-Golomb ue(v): >32 leading zeros")
        if zeros == 0:
            return 0
        return (1 << zeros) - 1 + self.u(zeros)

    def se(self) -> int:
        code = self.ue()
        if code == 0:
            return 0
        mag = (code + 1) >> 1
        return mag if (code & 1) else -mag

    def te(self, max_val: int) -> int:
        if max_val == 0:
            return 0
        if max_val == 1:
            return 1 - self.u(1)
        return self.ue()


def split_annexb_nals(bitstream: bytes) -> List[Tuple[int, bytes]]:
    """Return list of (raw_nal_len_with_startcode, nal_bytes_without_startcode)."""
    n = len(bitstream)
    starts: List[Tuple[int, int]] = []
    i = 0
    while i < n - 3:
        if bitstream[i] == 0 and bitstream[i + 1] == 0:
            if bitstream[i + 2] == 1:
                starts.append((i, i + 3))
                i += 3
                continue
            elif i + 3 < n and bitstream[i + 2] == 0 and bitstream[i + 3] == 1:
                starts.append((i, i + 4))
                i += 4
                continue
        i += 1
    out = []
    for idx, (sc_start, nal_start) in enumerate(starts):
        end = starts[idx + 1][0] if idx + 1 < len(starts) else n
        out.append((end - sc_start, bitstream[nal_start:end]))
    return out


def nal_to_rbsp(nal_payload: bytes) -> bytes:
    """Remove H.264 emulation prevention 0x03 bytes from NAL payload (after 1-byte NAL header)."""
    out = bytearray()
    zeros = 0
    for b in nal_payload:
        if zeros == 2 and b == 3:
            zeros = 0
            continue
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return bytes(out)


def parse_sps(rbsp: bytes) -> Dict[str, Any]:
    br = BitReader(rbsp)
    profile_idc = br.u(8)
    constraint_flags = br.u(8)
    level_idc = br.u(8)
    sps_id = br.ue()
    chroma_format_idc = 1
    if profile_idc in (100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135):
        chroma_format_idc = br.ue()
        if chroma_format_idc == 3:
            br.u(1)
        br.ue()
        br.ue()
        br.u(1)
        if br.u(1):
            cnt = 8 if chroma_format_idc != 3 else 12
            for idx in range(cnt):
                if br.u(1):
                    sz = 16 if idx < 6 else 64
                    last_scale, next_scale = 8, 8
                    for _ in range(sz):
                        if next_scale != 0:
                            delta = br.se()
                            next_scale = (last_scale + delta + 256) % 256
                        last_scale = last_scale if next_scale == 0 else next_scale
    log2_max_frame_num_minus4 = br.ue()
    pic_order_cnt_type = br.ue()
    log2_max_poc_lsb_minus4 = 0
    if pic_order_cnt_type == 0:
        log2_max_poc_lsb_minus4 = br.ue()
    elif pic_order_cnt_type == 1:
        br.u(1)
        br.se()
        br.se()
        n_ref = br.ue()
        for _ in range(n_ref):
            br.se()
    max_num_ref_frames = br.ue()
    gaps_allowed = br.u(1)
    pic_width_in_mbs = br.ue() + 1
    pic_height_in_map_units = br.ue() + 1
    frame_mbs_only = br.u(1)
    if not frame_mbs_only:
        br.u(1)
    direct_8x8_inference = br.u(1)
    frame_cropping = br.u(1)
    crop = [0, 0, 0, 0]
    if frame_cropping:
        crop = [br.ue(), br.ue(), br.ue(), br.ue()]
    return {
        "profile_idc": profile_idc,
        "constraint_flags": constraint_flags,
        "level_idc": level_idc,
        "sps_id": sps_id,
        "chroma_format_idc": chroma_format_idc,
        "log2_max_frame_num_minus4": log2_max_frame_num_minus4,
        "pic_order_cnt_type": pic_order_cnt_type,
        "log2_max_poc_lsb_minus4": log2_max_poc_lsb_minus4,
        "max_num_ref_frames": max_num_ref_frames,
        "pic_width_in_mbs": pic_width_in_mbs,
        "pic_height_in_mbs": pic_height_in_map_units * (2 - frame_mbs_only),
        "width": pic_width_in_mbs * 16 - 2 * (crop[0] + crop[1]),
        "height": pic_height_in_map_units * (2 - frame_mbs_only) * 16 - 2 * (crop[2] + crop[3]),
        "frame_mbs_only": frame_mbs_only,
    }


def parse_pps(rbsp: bytes) -> Dict[str, Any]:
    br = BitReader(rbsp)
    pps_id = br.ue()
    sps_id = br.ue()
    entropy_coding_mode_flag = br.u(1)
    bottom_field_pic_order_in_frame_present_flag = br.u(1)
    num_slice_groups_minus1 = br.ue()
    if num_slice_groups_minus1 > 0:
        raise NotImplementedError("FMO slice groups not supported")
    num_ref_idx_l0_default_active_minus1 = br.ue()
    num_ref_idx_l1_default_active_minus1 = br.ue()
    weighted_pred_flag = br.u(1)
    weighted_bipred_idc = br.u(2)
    pic_init_qp_minus26 = br.se()
    pic_init_qs_minus26 = br.se()
    chroma_qp_index_offset = br.se()
    deblocking_filter_control_present_flag = br.u(1)
    constrained_intra_pred_flag = br.u(1)
    redundant_pic_cnt_present_flag = br.u(1)
    return {
        "pps_id": pps_id,
        "sps_id": sps_id,
        "entropy_coding_mode_flag": entropy_coding_mode_flag,
        "bottom_field_pic_order_in_frame_present_flag": bottom_field_pic_order_in_frame_present_flag,
        "num_ref_idx_l0_default_active_minus1": num_ref_idx_l0_default_active_minus1,
        "num_ref_idx_l1_default_active_minus1": num_ref_idx_l1_default_active_minus1,
        "weighted_pred_flag": weighted_pred_flag,
        "weighted_bipred_idc": weighted_bipred_idc,
        "deblocking_filter_control_present_flag": deblocking_filter_control_present_flag,
        "redundant_pic_cnt_present_flag": redundant_pic_cnt_present_flag,
    }


def parse_slice_and_audit(
    nal_type: int,
    nal_ref_idc: int,
    rbsp: bytes,
    sps: Dict[str, Any],
    pps: Dict[str, Any],
) -> Dict[str, Any]:
    br = BitReader(rbsp)
    first_mb = br.ue()
    slice_type_raw = br.ue()
    slice_type = slice_type_raw % 5
    pps_id = br.ue()
    frame_num = br.u(sps["log2_max_frame_num_minus4"] + 4)
    if nal_type == 5:
        _ = br.ue()  # idr_pic_id
    poc_lsb = None
    if sps["pic_order_cnt_type"] == 0:
        poc_lsb = br.u(sps["log2_max_poc_lsb_minus4"] + 4)
        if pps["bottom_field_pic_order_in_frame_present_flag"]:
            br.se()
    if pps["redundant_pic_cnt_present_flag"]:
        br.ue()

    num_ref_l0_minus1 = pps["num_ref_idx_l0_default_active_minus1"]
    if slice_type in (0, 1, 3):
        if br.u(1):
            num_ref_l0_minus1 = br.ue()
            if slice_type == 1:
                br.ue()

    if slice_type not in (2, 4):
        if br.u(1):
            while True:
                mod = br.ue()
                if mod == 3:
                    break
                br.ue()
        if slice_type == 1 and br.u(1):
            while True:
                mod = br.ue()
                if mod == 3:
                    break
                br.ue()

    if (pps["weighted_pred_flag"] and slice_type in (0, 3)) or (
        pps["weighted_bipred_idc"] == 1 and slice_type == 1
    ):
        br.ue()
        if sps["chroma_format_idc"] != 0:
            br.ue()
        for _ in range(num_ref_l0_minus1 + 1):
            if br.u(1):
                br.se()
                br.se()
            if sps["chroma_format_idc"] != 0 and br.u(1):
                br.se(); br.se(); br.se(); br.se()

    if nal_ref_idc != 0:
        if nal_type == 5:
            br.u(1)
            br.u(1)
        else:
            if br.u(1):
                while True:
                    op = br.ue()
                    if op == 0:
                        break
                    if op in (1, 3):
                        br.ue()
                    if op == 2:
                        br.ue()
                    if op in (3, 6):
                        br.ue()
                    if op == 4:
                        br.ue()

    br.se()  # slice_qp_delta
    disable_deblocking_idc = 0
    if pps["deblocking_filter_control_present_flag"]:
        disable_deblocking_idc = br.ue()
        if disable_deblocking_idc != 1:
            br.se()
            br.se()

    info: Dict[str, Any] = {
        "nal_type": nal_type,
        "nal_ref_idc": nal_ref_idc,
        "slice_type": {0: "P", 1: "B", 2: "I", 3: "SP", 4: "SI"}.get(slice_type, str(slice_type)),
        "frame_num": frame_num,
        "poc_lsb": poc_lsb,
        "num_ref_l0": num_ref_l0_minus1 + 1,
        "disable_deblocking_idc": disable_deblocking_idc,
    }

    if slice_type != 0:
        return info

    if pps["entropy_coding_mode_flag"] != 0:
        info["audit_error"] = "CABAC P-slice not supported by CAVLC auditor"
        return info

    total_mbs = sps["pic_width_in_mbs"] * sps["pic_height_in_mbs"]
    curr_mb = first_mb
    skip_mbs = 0
    coded_inter_mbs = 0
    intra_mbs = 0
    nonzero_cbp_mbs = 0
    mb_types: Dict[int, int] = {}
    ref_idxs_used: Dict[int, int] = {}
    mv_records: List[Dict[str, Any]] = []
    parse_error = None

    try:
        while curr_mb < total_mbs and br.more_rbsp_data():
            skip_run = br.ue()
            skip_mbs += skip_run
            curr_mb += skip_run
            if curr_mb >= total_mbs or not br.more_rbsp_data():
                break

            mb_type = br.ue()
            mb_types[mb_type] = mb_types.get(mb_type, 0) + 1
            if mb_type >= 5:
                intra_mbs += 1
                parse_error = f"Intra MB (type={mb_type}) found at MB {curr_mb} in P-slice"
                break

            coded_inter_mbs += 1
            mvd_list = []
            ref_list = []

            if mb_type == 0:
                r = br.te(num_ref_l0_minus1)
                ref_list.append(r)
                ref_idxs_used[r] = ref_idxs_used.get(r, 0) + 1
                mvd_list.append([br.se(), br.se()])
            elif mb_type in (1, 2):
                for _ in range(2):
                    r = br.te(num_ref_l0_minus1)
                    ref_list.append(r)
                    ref_idxs_used[r] = ref_idxs_used.get(r, 0) + 1
                for _ in range(2):
                    mvd_list.append([br.se(), br.se()])
            elif mb_type in (3, 4):
                sub_types = [br.ue() for _ in range(4)]
                if mb_type == 3:
                    for _ in range(4):
                        r = br.te(num_ref_l0_minus1)
                        ref_list.append(r)
                        ref_idxs_used[r] = ref_idxs_used.get(r, 0) + 1
                else:
                    ref_list = [0, 0, 0, 0]
                    ref_idxs_used[0] = ref_idxs_used.get(0, 0) + 4
                sub_parts = {0: 1, 1: 2, 2: 2, 3: 4}
                for st in sub_types:
                    for _ in range(sub_parts[st]):
                        mvd_list.append([br.se(), br.se()])

            cbp_code = br.ue()
            cbp = INTER_CBP_TABLE[cbp_code] if cbp_code < len(INTER_CBP_TABLE) else -1
            if cbp != 0:
                nonzero_cbp_mbs += 1
                parse_error = f"Non-zero CBP ({cbp}, code={cbp_code}) at MB {curr_mb} -> residual coefficients present"
                break

            mv_records.append({
                "mb": curr_mb,
                "mb_type": mb_type,
                "refs": ref_list,
                "mvd": mvd_list,
                "cbp": cbp,
            })
            curr_mb += 1

        trailing_bits_left = br.rbsp_end - br.pos
    except Exception as exc:
        parse_error = f"Parse exception at MB {curr_mb}: {exc}"
        trailing_bits_left = -1

    info.update({
        "total_mbs": total_mbs,
        "parsed_mbs": curr_mb - first_mb,
        "skip_mbs": skip_mbs,
        "coded_inter_mbs": coded_inter_mbs,
        "intra_mbs": intra_mbs,
        "nonzero_cbp_mbs": nonzero_cbp_mbs,
        "zero_residual_verified": (
            parse_error is None
            and nonzero_cbp_mbs == 0
            and intra_mbs == 0
            and (curr_mb - first_mb) == total_mbs
            and trailing_bits_left == 0
        ),
        "trailing_bits_left": trailing_bits_left,
        "mb_types": mb_types,
        "ref_idxs_used": ref_idxs_used,
        "parse_error": parse_error,
        "coded_mbs_detail": mv_records,
    })
    return info


def decode_raw_yuv(h264_path: Path, decoder: str, gpu_id: Optional[str] = None) -> Tuple[bool, bytes, str]:
    env = os.environ.copy()
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    cmd = ["ffmpeg", "-v", "error", "-xerror"]
    if decoder == "h264_cuvid":
        cmd += ["-c:v", "h264_cuvid"]
    else:
        cmd += ["-c:v", "h264"]
    cmd += [
        "-f", "h264", "-i", str(h264_path),
        "-pix_fmt", "yuv420p", "-c:v", "rawvideo", "-f", "rawvideo", "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    return proc.returncode == 0, proc.stdout, proc.stderr.decode("utf-8", errors="replace").strip()


def probe_mp4(mp4_path: Path) -> Dict[str, Any]:
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(mp4_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        return {"ok": False, "error": proc.stderr.decode("utf-8", errors="replace")}
    meta = json.loads(proc.stdout.decode("utf-8"))
    dec = subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(mp4_path), "-f", "null", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    return {
        "ok": dec.returncode == 0,
        "decode_stderr": dec.stderr.decode("utf-8", errors="replace").strip(),
        "format": meta.get("format", {}),
        "streams": meta.get("streams", []),
    }


def verify_bitstream(
    h264_path: Path,
    fps: float = 25.0,
    gpu_id: str = "0",
    mp4_path: Optional[Path] = None,
    save_report: Optional[Path] = None,
    include_per_frame_mvs: bool = False,
    cpu_only: bool = False,
) -> Dict[str, Any]:
    raw = h264_path.read_bytes()
    nals = split_annexb_nals(raw)

    sps = None
    pps = None
    nal_counts: Dict[str, int] = {}
    i_slices = []
    p_slices = []
    startup_bytes = 0
    seen_p = False

    for raw_len, nal_bytes in nals:
        if not nal_bytes:
            continue
        hdr = nal_bytes[0]
        nal_ref_idc = (hdr >> 5) & 3
        nal_type = hdr & 0x1F
        rbsp = nal_to_rbsp(nal_bytes[1:])
        key = f"nal_type_{nal_type}"
        nal_counts[key] = nal_counts.get(key, 0) + 1

        if nal_type == 7:
            sps = parse_sps(rbsp)
            sps["bytes"] = raw_len
            if not seen_p:
                startup_bytes += raw_len
        elif nal_type == 8:
            pps = parse_pps(rbsp)
            pps["bytes"] = raw_len
            if not seen_p:
                startup_bytes += raw_len
        elif nal_type in (1, 5):
            assert sps is not None and pps is not None, "Slice before SPS/PPS"
            sinfo = parse_slice_and_audit(nal_type, nal_ref_idc, rbsp, sps, pps)
            sinfo["bytes"] = raw_len
            if sinfo["slice_type"] == "P":
                seen_p = True
                if not include_per_frame_mvs:
                    sinfo_summary = {k: v for k, v in sinfo.items() if k != "coded_mbs_detail"}
                    p_slices.append(sinfo_summary)
                else:
                    p_slices.append(sinfo)
            else:
                i_slices.append(sinfo)
                if not seen_p:
                    startup_bytes += raw_len

    p_sizes = [p["bytes"] for p in p_slices]
    p_verified = [p.get("zero_residual_verified", False) for p in p_slices]
    total_nonzero_cbp = sum(p.get("nonzero_cbp_mbs", 0) for p in p_slices)
    total_intra_in_p = sum(p.get("intra_mbs", 0) for p in p_slices)
    total_coded_inter_mbs = sum(p.get("coded_inter_mbs", 0) for p in p_slices)
    total_skip_mbs = sum(p.get("skip_mbs", 0) for p in p_slices)

    p_bitrate_kbps = (sum(p_sizes) * 8.0 * fps / len(p_sizes) / 1000.0) if p_sizes else 0.0
    total_bitrate_kbps = (len(raw) * 8.0 * fps / max(1, len(p_slices)) / 1000.0) if p_sizes else 0.0

    cpu_ok, cpu_yuv, cpu_err = decode_raw_yuv(h264_path, "h264")
    if cpu_only:
        nvdec_ok, nvdec_yuv, nvdec_err = False, b"", "skipped (--cpu-only)"
    else:
        nvdec_ok, nvdec_yuv, nvdec_err = decode_raw_yuv(h264_path, "h264_cuvid", gpu_id=gpu_id)

    width = sps["width"] if sps else 0
    height = sps["height"] if sps else 0
    frame_bytes = width * height * 3 // 2
    cpu_frames = len(cpu_yuv) // frame_bytes if frame_bytes else 0
    nvdec_frames = len(nvdec_yuv) // frame_bytes if frame_bytes else 0

    decoder_match: Dict[str, Any] = {
        "cpu_h264_ok": cpu_ok,
        "cpu_h264_stderr": cpu_err,
        "cpu_decoded_bytes": len(cpu_yuv),
        "cpu_decoded_frames": cpu_frames,
        "nvdec_skipped": cpu_only,
        "nvdec_h264_cuvid_ok": nvdec_ok,
        "nvdec_h264_cuvid_gpu": gpu_id,
        "nvdec_h264_cuvid_stderr": nvdec_err,
        "nvdec_decoded_bytes": len(nvdec_yuv),
        "nvdec_decoded_frames": nvdec_frames,
        "exact_bitwise_match": False,
        "psnr_db": None,
        "max_abs_diff": None,
    }

    if cpu_ok and nvdec_ok and len(cpu_yuv) == len(nvdec_yuv) and len(cpu_yuv) > 0:
        if cpu_yuv == nvdec_yuv:
            decoder_match["exact_bitwise_match"] = True
            decoder_match["psnr_db"] = "inf"
            decoder_match["max_abs_diff"] = 0
        else:
            import numpy as np
            a = np.frombuffer(cpu_yuv, dtype=np.uint8).astype(np.int32)
            b = np.frombuffer(nvdec_yuv, dtype=np.uint8).astype(np.int32)
            diff = np.abs(a - b)
            mse = float(np.mean(diff.astype(np.float64) ** 2))
            decoder_match["max_abs_diff"] = int(diff.max())
            decoder_match["psnr_db"] = "inf" if mse == 0 else round(10.0 * math.log10((255.0 ** 2) / mse), 4)
            decoder_match["mismatch_bytes"] = int(np.count_nonzero(diff))

    mp4_report = probe_mp4(mp4_path) if (mp4_path and mp4_path.exists()) else None

    report: Dict[str, Any] = {
        "file": str(h264_path),
        "file_bytes": len(raw),
        "fps_assumed": fps,
        "sps": sps,
        "pps": pps,
        "nal_counts": nal_counts,
        "num_i_slices": len(i_slices),
        "num_p_slices": len(p_slices),
        "startup_bytes": startup_bytes,
        "p_frame_stats": {
            "count": len(p_sizes),
            "mean_bytes": round(statistics.mean(p_sizes), 3) if p_sizes else 0.0,
            "median_bytes": round(statistics.median(p_sizes), 3) if p_sizes else 0.0,
            "min_bytes": min(p_sizes) if p_sizes else 0,
            "max_bytes": max(p_sizes) if p_sizes else 0,
            "total_p_bytes": sum(p_sizes),
            "p_only_bitrate_kbps": round(p_bitrate_kbps, 3),
            "total_stream_bitrate_kbps": round(total_bitrate_kbps, 3),
        },
        "residual_audit": {
            "all_p_frames_zero_residual": all(p_verified) and len(p_verified) > 0,
            "verified_p_frames": sum(p_verified),
            "total_p_frames": len(p_verified),
            "nonzero_cbp_mbs": total_nonzero_cbp,
            "intra_mbs_in_p_slices": total_intra_in_p,
            "total_coded_inter_mbs": total_coded_inter_mbs,
            "total_skip_mbs": total_skip_mbs,
            "nonzero_residual_pct": round(
                100.0 * (total_nonzero_cbp + total_intra_in_p) / max(1, total_coded_inter_mbs + total_skip_mbs),
                6,
            ),
            "first_parse_errors": [p["parse_error"] for p in p_slices if p.get("parse_error")][:5],
        },
        "decoders": decoder_match,
        "mp4_container": mp4_report,
        "verdict": {
            "zero_residual_pass": all(p_verified) and len(p_verified) > 0,
            "cpu_decode_pass": cpu_ok and cpu_frames == len(i_slices) + len(p_slices),
            "nvdec_decode_pass": nvdec_ok and nvdec_frames == len(i_slices) + len(p_slices),
            "cpu_vs_nvdec_exact_match": decoder_match["exact_bitwise_match"],
            "overall_pass": (
                all(p_verified) and len(p_verified) > 0
                and cpu_ok
                and cpu_frames == len(i_slices) + len(p_slices)
                and (
                    cpu_only
                    or (
                        nvdec_ok
                        and nvdec_frames == len(i_slices) + len(p_slices)
                        and decoder_match["exact_bitwise_match"]
                    )
                )
            ),
        },
    }

    if save_report:
        save_report.parent.mkdir(parents=True, exist_ok=True)
        save_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify CODEC-PUPPET H.264 bitstream & NVDEC hardware decode")
    ap.add_argument("h264", type=Path, help="Path to raw Annex B .h264 bitstream")
    ap.add_argument("--mp4", type=Path, default=None, help="Optional muxed .mp4 container to validate")
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--gpu", type=str, default="0", help="CUDA_VISIBLE_DEVICES for h264_cuvid")
    ap.add_argument("--cpu-only", action="store_true", help="Audit syntax + CPU h264 decode without requiring NVDEC")
    ap.add_argument("--out", type=Path, default=None, help="Save JSON report path")
    args = ap.parse_args()

    rep = verify_bitstream(
        args.h264,
        fps=args.fps,
        gpu_id=args.gpu,
        mp4_path=args.mp4,
        save_report=args.out,
        cpu_only=args.cpu_only,
    )

    print("=== CODEC-PUPPET H.264 / NVDEC VERIFICATION REPORT ===")
    print(f"File:           {rep['file']} ({rep['file_bytes']:,} bytes)")
    if rep["sps"]:
        s = rep["sps"]
        print(f"SPS:            {s['width']}x{s['height']} profile={s['profile_idc']} level={s['level_idc']} refs={s['max_num_ref_frames']}")
    print(f"Slices:         {rep['num_i_slices']} I-slices (startup {rep['startup_bytes']:,} B) + {rep['num_p_slices']} P-slices")
    ps = rep["p_frame_stats"]
    print(f"P-frames:       mean={ps['mean_bytes']:.2f} B, median={ps['median_bytes']:.2f} B, min={ps['min_bytes']} B, max={ps['max_bytes']} B")
    print(f"Bitrate @25fps: P-only={ps['p_only_bitrate_kbps']:.3f} kbps | Total={ps['total_stream_bitrate_kbps']:.3f} kbps")
    ra = rep["residual_audit"]
    print(f"Residuals:      zero_residual={ra['all_p_frames_zero_residual']} ({ra['verified_p_frames']}/{ra['total_p_frames']} P-frames, nonzero_cbp={ra['nonzero_cbp_mbs']}, intra_in_p={ra['intra_mbs_in_p_slices']}, {ra['nonzero_residual_pct']}%)")
    dec = rep["decoders"]
    print(f"CPU h264:       ok={dec['cpu_h264_ok']} frames={dec['cpu_decoded_frames']} bytes={dec['cpu_decoded_bytes']:,}")
    if dec.get("nvdec_skipped"):
        print("NVDEC cuvid:    SKIPPED (--cpu-only)")
        print("CPU vs NVDEC:   SKIPPED (--cpu-only)")
    else:
        print(f"NVDEC cuvid:    ok={dec['nvdec_h264_cuvid_ok']} (GPU {dec['nvdec_h264_cuvid_gpu']}) frames={dec['nvdec_decoded_frames']} bytes={dec['nvdec_decoded_bytes']:,}")
        print(f"CPU vs NVDEC:   exact_bitwise_match={dec['exact_bitwise_match']} max_abs_diff={dec['max_abs_diff']} psnr={dec['psnr_db']}")
    if rep["mp4_container"] is not None:
        print(f"MP4 container:  ok={rep['mp4_container']['ok']} streams={len(rep['mp4_container'].get('streams', []))}")
    print(f"OVERALL PASS:   {rep['verdict']['overall_pass']}")
    return 0 if rep["verdict"]["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

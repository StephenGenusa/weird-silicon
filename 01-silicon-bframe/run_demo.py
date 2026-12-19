#!/usr/bin/env python3
"""Zero-dependency (stdlib + ffmpeg) demo for SILICON-BFRAME (MIT License).

Prepends any RGB image as a single lossless I_PCM IDR frame onto the static
compiled H.264 neural network bitstream (static_nn.h264, 0 residual coeffs),
executes all 32 B-frame CNN layers inside a standard hardware or software video
decoder (Apple VideoToolbox, NVIDIA NVDEC, or CPU FFmpeg), and writes the
denoised RGB PNG output.

Requires only Python 3 (stdlib) and ffmpeg - zero PyTorch, NumPy, or CUDA.
"""
from __future__ import annotations

import argparse
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Tuple

from audit_zero_residual import audit_h264, split_annex_b, verify_itu_reference


class _BitWriter:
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
        code_num = val + 1
        k = code_num.bit_length() - 1
        if k > 0:
            self.write_bits(0, k)
        self.write_bits(code_num, k + 1)

    def write_se(self, val: int) -> None:
        if val == 0:
            self.write_ue(0)
        elif val > 0:
            self.write_ue(2 * val - 1)
        else:
            self.write_ue(-2 * val)

    def align_zero(self) -> None:
        while self._nbits != 0:
            self.write_bit(0)

    def write_bytes_aligned(self, data: bytes) -> None:
        self._buf.extend(data)

    def rbsp_trailing_bits(self) -> None:
        self.write_bit(1)
        self.align_zero()

    def get_bytes(self) -> bytes:
        return bytes(self._buf)


def _rbsp_to_ebsp(rbsp: bytes) -> bytes:
    out = bytearray()
    zeros = 0
    for b in rbsp:
        if zeros == 2 and b <= 3:
            out.append(3)
            zeros = 0
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return bytes(out)


def encode_idr_ipcm_stdlib(y_plane: bytearray, width: int, height: int) -> bytes:
    """Pure-stdlib H.264 lossless I_PCM IDR NAL (long_term_ref=True, deblock OFF)."""
    bw = _BitWriter()
    bw.write_ue(0)        # first_mb_in_slice
    bw.write_ue(7)        # slice_type = I (all I)
    bw.write_ue(0)        # pic_parameter_set_id
    bw.write_bits(0, 8)   # frame_num = 0
    bw.write_ue(0)        # idr_pic_id = 0
    bw.write_bits(0, 8)   # pic_order_cnt_lsb = 0
    bw.write_bit(0)       # no_output_of_prior_pics_flag = 0
    bw.write_bit(1)       # long_term_reference_flag = 1
    bw.write_se(0)        # slice_qp_delta
    bw.write_ue(1)        # disable_deblocking_filter_idc = 1 (OFF)

    uv_flat = bytes([128]) * 128  # 8x8 U + 8x8 V neutral chroma
    mb_w = width // 16
    mb_h = height // 16
    for my in range(mb_h):
        row_base = my * 16
        for mx in range(mb_w):
            bw.write_ue(25)  # I_PCM
            bw.align_zero()
            x0 = mx * 16
            blk = bytearray(256)
            for dy in range(16):
                src = (row_base + dy) * width + x0
                blk[dy * 16 : (dy + 1) * 16] = y_plane[src : src + 16]
            bw.write_bytes_aligned(blk)
            bw.write_bytes_aligned(uv_flat)

    bw.rbsp_trailing_bits()
    header = (3 << 5) | 5
    return b"\x00\x00\x00\x01" + bytes([header]) + _rbsp_to_ebsp(bw.get_bytes())


def load_rgb_via_ffmpeg(img_path: Path, width: int, height: int) -> bytes:
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(img_path),
        "-vf", f"scale={width}:{height}:flags=bilinear",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0 or len(res.stdout) != width * height * 3:
        raise RuntimeError(f"ffmpeg failed reading {img_path}: {res.stderr.decode(errors='ignore').strip()}")
    return res.stdout


def save_rgb_via_ffmpeg(rgb_bytes: bytes, width: int, height: int, out_path: Path) -> None:
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-i", "-", str(out_path),
    ]
    res = subprocess.run(cmd, input=rgb_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed writing {out_path}: {res.stderr.decode(errors='ignore').strip()}")


def pack_rgb_to_canvas(rgb: bytes, tile_w: int, tile_h: int, pad_px: int = 16) -> bytearray:
    inner_w = tile_w - 2 * pad_px
    inner_h = tile_h - 2 * pad_px
    canvas_w = 6 * tile_w
    canvas_h = 2 * tile_h
    canvas = bytearray(canvas_w * canvas_h)

    for c in range(3):
        # Extract channel c into edge-padded (tile_h x tile_w) tile at (0, c)
        tx0 = c * tile_w
        for ty in range(tile_h):
            sy = min(max(ty - pad_px, 0), inner_h - 1)
            row_out_off = ty * canvas_w + tx0
            sy_base = sy * inner_w
            left_px = rgb[(sy_base + 0) * 3 + c]
            right_px = rgb[(sy_base + inner_w - 1) * 3 + c]
            canvas[row_out_off : row_out_off + pad_px] = bytes([left_px]) * pad_px
            for sx in range(inner_w):
                canvas[row_out_off + pad_px + sx] = rgb[(sy_base + sx) * 3 + c]
            canvas[row_out_off + pad_px + inner_w : row_out_off + tile_w] = bytes([right_px]) * pad_px
    return canvas


def unpack_canvas_to_rgb(last_y: bytes, tile_w: int, tile_h: int, crop_px: int = 16) -> bytes:
    inner_w = tile_w - 2 * crop_px
    inner_h = tile_h - 2 * crop_px
    canvas_w = 6 * tile_w
    out = bytearray(inner_w * inner_h * 3)
    for c in range(3):
        tx0 = c * tile_w + crop_px
        for y in range(inner_h):
            src_row = (y + crop_px) * canvas_w + tx0
            dst_row = y * inner_w
            for x in range(inner_w):
                out[(dst_row + x) * 3 + c] = last_y[src_row + x]
    return bytes(out)


def split_sps_pps_and_bframes(raw: bytes) -> Tuple[bytes, bytes]:
    nals = split_annex_b(raw)
    sps_pps = bytearray()
    bframes = bytearray()
    for nal in nals:
        nal_type = nal[0] & 0x1F
        chunk = b"\x00\x00\x00\x01" + nal
        if nal_type in (7, 8):
            sps_pps.extend(chunk)
        elif nal_type == 1:
            bframes.extend(chunk)
    if not sps_pps or not bframes:
        raise RuntimeError("Invalid static_nn.h264: expected SPS, PPS, and 32 B-frame NALs")
    return bytes(sps_pps), bytes(bframes)


def decode_h264_y_planes(h264_path: Path, hwaccel: str) -> Tuple[bytes, float]:
    cmd = ["ffmpeg", "-v", "error"]
    if hwaccel == "videotoolbox":
        cmd += ["-hwaccel", "videotoolbox"]
    elif hwaccel == "cuda":
        cmd += ["-threads", "1", "-hwaccel", "cuda"]
    cmd += ["-i", str(h264_path), "-f", "rawvideo", "-pix_fmt", "gray", "-"]

    t0 = time.perf_counter()
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg ({hwaccel}) failed: {res.stderr.decode(errors='ignore').strip()}")
    return res.stdout, elapsed_ms


def resolve_hwaccel(choice: str) -> str:
    if choice != "auto":
        return choice
    if platform.system() == "Darwin":
        return "videotoolbox"
    return "none"


def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Run SILICON-BFRAME static_nn.h264 via FFmpeg / hardware video decoder")
    ap.add_argument("--bitstream", type=Path, default=here / "static_nn.h264", help="Compiled static NN .h264 file")
    ap.add_argument("--input", type=Path, default=here / "sample_noisy.png", help="Noisy input RGB image")
    ap.add_argument("--output", type=Path, default=here / "denoised.png", help="Denoised RGB output PNG path")
    ap.add_argument("--hwaccel", choices=["auto", "none", "videotoolbox", "cuda"], default="auto")
    ap.add_argument("--verify-bit-exact", action="store_true", help="Also decode on CPU and assert 0 differing pixels vs hwaccel")
    ap.add_argument("--keep-stream", type=Path, default=None, help="Optional path to save the combined [IDR + static_nn] .h264")
    args = ap.parse_args()

    audit = audit_h264(str(args.bitstream))
    width = int(audit["sps"]["width"])
    height = int(audit["sps"]["height"])
    tile_w = width // 6
    tile_h = height // 2
    pad_px = 16
    inner_w = tile_w - 2 * pad_px
    inner_h = tile_h - 2 * pad_px
    frame_size = width * height

    print(
        f"[audit] {args.bitstream.name}: {width}x{height} ({tile_w}x{tile_h} tiles) | "
        f"{audit['b_slices']} B-frames | {audit['total_b_macroblocks_parsed']:,} MBs | "
        f"{audit['total_residual_coefficients']} residual coeffs | "
        f"weights [{audit['weight_range'][0]}, {audit['weight_range'][1]}]"
    )
    if audit["total_residual_coefficients"] != 0:
        raise RuntimeError("Expected 0 residual coefficients in static_nn bitstream")

    noisy_rgb = load_rgb_via_ffmpeg(args.input, inner_w, inner_h)
    sps_pps, bframes = split_sps_pps_and_bframes(args.bitstream.read_bytes())
    canvas0 = pack_rgb_to_canvas(noisy_rgb, tile_w=tile_w, tile_h=tile_h, pad_px=pad_px)
    idr_nal = encode_idr_ipcm_stdlib(canvas0, width=width, height=height)
    full_stream = sps_pps + idr_nal + bframes

    if args.keep_stream is not None:
        stream_path = args.keep_stream
        stream_path.write_bytes(full_stream)
        cleanup = False
    else:
        tmp = tempfile.NamedTemporaryFile(suffix=".h264", delete=False)
        tmp.write(full_stream)
        tmp.close()
        stream_path = Path(tmp.name)
        cleanup = True

    try:
        hw = resolve_hwaccel(args.hwaccel)
        try:
            raw_y, ms = decode_h264_y_planes(stream_path, hw)
        except RuntimeError:
            if args.hwaccel == "auto" and hw != "none":
                hw = "none"
                raw_y, ms = decode_h264_y_planes(stream_path, hw)
            else:
                raise

        n_frames = len(raw_y) // frame_size
        print(f"[decode] backend={hw} | decoded {n_frames} frames ({len(raw_y):,} px) in {ms:.1f} ms")

        if args.verify_bit_exact:
            if hw != "none":
                cpu_y, cpu_ms = decode_h264_y_planes(stream_path, "none")
                exact = (raw_y == cpu_y)
                diff_px = 0 if exact else sum(a != b for a, b in zip(raw_y, cpu_y))
                print(f"[verify] {hw} vs CPU h264: diff_pixels={diff_px} / {len(raw_y):,} (CPU {cpu_ms:.1f} ms)")
                if not exact:
                    return 1
            else:
                t_ref = time.perf_counter()
                diff_px, checked_px = verify_itu_reference(full_stream, raw_y)
                ref_ms = (time.perf_counter() - t_ref) * 1000.0
                print(
                    f"[verify] CPU h264 vs ITU-T H.264 ref: diff_pixels={diff_px} / {checked_px:,} "
                    f"(ref {ref_ms:.1f} ms)"
                )
                if diff_px != 0:
                    return 1

        last_y = raw_y[(n_frames - 1) * frame_size : n_frames * frame_size]
        denoised_rgb = unpack_canvas_to_rgb(last_y, tile_w=tile_w, tile_h=tile_h, crop_px=pad_px)
        save_rgb_via_ffmpeg(denoised_rgb, inner_w, inner_h, args.output)
        print(f"[done] saved denoised {inner_w}x{inner_h} RGB output -> {args.output}")
    finally:
        if cleanup and stream_path.exists():
            stream_path.unlink()

    return 0


if __name__ == "__main__":
    sys.exit(main())

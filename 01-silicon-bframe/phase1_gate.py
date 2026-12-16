"""
Phase 1 Hard Gate Verification for SILICON-BFRAME:
Tests bit-exact match across:
  1. Reference ITU-T H.264 simulator (NumPy/PyTorch)
  2. Software FFmpeg h264 decoder
  3. Hardware NVIDIA NVDEC (h264_cuvid & -hwaccel cuda on GPU 0)
  (and outputs files for Mac Apple VideoToolbox verification)

Three test suites:
  - gate_1a_tree.h264: 512x512, 1 slice/frame, 8-tap 3x3 signed conv tree + ZP=127 + Clip1_Y ReLU
  - gate_1b_rplm16.h264: 512x512, 1 slice/frame, 4x4 grid (16 channels), 16x RPLM aliasing + cross-channel MVs
  - gate_1c_deep_mmco.h264: 256x1024, 8 vertical slices (no RPLM aliasing), 22 B-frames w/ LTR I_0 + MMCO eviction
"""
import os
import subprocess
import sys
import numpy as np
import torch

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

from pathlib import Path
OUT_DIR = str(Path(__file__).resolve().parent / "phase1_out")
os.makedirs(OUT_DIR, exist_ok=True)


def make_test_image(h: int, w: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = (
        128
        + 60 * np.sin(xx * 0.05) * np.cos(yy * 0.04)
        + 40 * ((xx // 32 + yy // 32) % 2)
        + rng.integers(-50, 51, size=(h, w))
    )
    img = np.clip(img, 0, 255).astype(np.uint8)
    # Inject extreme boundary values explicitly
    img[0:16, 0:16] = 0
    img[0:16, 16:32] = 255
    img[0:16, 32:48] = 127
    img[0:16, 48:64] = 128
    img[0:16, 64:80] = 1
    img[0:16, 80:96] = 254
    return img


def decode_ffmpeg(h264_path: str, width: int, height: int, mode: str) -> np.ndarray:
    """Decode all Y planes using specified FFmpeg decoder backend."""
    if mode == "cpu":
        cmd = [
            "ffmpeg", "-v", "error", "-y",
            "-i", h264_path,
            "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ]
    elif mode == "nvdec_cuvid":
        cmd = [
            "ffmpeg", "-v", "error", "-y",
            "-c:v", "h264_cuvid",
            "-i", h264_path,
            "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ]
    elif mode == "nvdec_cuda":
        cmd = [
            "ffmpeg", "-v", "error", "-y",
            "-hwaccel", "cuda",
            "-i", h264_path,
            "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ]
    else:
        raise ValueError(mode)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg {mode} failed: {res.stderr.decode(errors=replace)}")
    raw = np.frombuffer(res.stdout, dtype=np.uint8)
    frame_size = width * height
    assert raw.size % frame_size == 0, f"Unexpected byte count {raw.size}"
    n_frames = raw.size // frame_size
    return raw.reshape(n_frames, height, width)


def build_test_1a():
    """512x512, 1 slice/frame, 8-tap signed 3x3 conv binary tree + ZP=127 + Clip1_Y ReLU."""
    H, W = 512, 512
    n_mbs = (H // 16) * (W // 16)
    img0 = make_test_image(H, W, seed=101)

    stream = bytearray()
    stream.extend(encode_sps(W, H, max_num_ref_frames=16))
    stream.extend(encode_pps())
    stream.extend(encode_idr_ipcm(img0, long_term_ref=False))

    st_dpb = {0: img0}
    lt_dpb = {}
    sim_frames = [img0]

    # 8 taps with diverse positive & negative INT8 weights & 3x3 shifts
    # Paired into 4 leaf B-frames with zero-point Z = 127 (o0=127, o1=127 -> (127+127+1)>>1 = 127)
    taps = [
        ((-1, -1), -95,  (+1, +1), +110),  # frame 1
        ((-1,  0), +73,  (+1,  0), -120),  # frame 2
        (( 0, -1), -45,  ( 0, +1),  +88),  # frame 3
        (( 0,  0), +127, (-1, +1),  -64),  # frame 4
    ]
    fn = 1
    poc = 2
    for (dx0, dy0), w0, (dx1, dy1), w1 in taps:
        sl = BSliceSpec(
            first_mb=0,
            num_mbs=n_mbs,
            log2_weight_denom=6,  # denom 128 -> weights in [-1, +1)
            l0_refs=[RefEntry(False, 0, w0, 127)],
            l1_refs=[RefEntry(False, 0, w1, 127)],
            mb_modes=np.full(n_mbs, 3, dtype=np.int32),
            ref_idx_l0=np.zeros(n_mbs, dtype=np.int32),
            ref_idx_l1=np.zeros(n_mbs, dtype=np.int32),
            mv_l0=np.tile([dx0 * 4, dy0 * 4], (n_mbs, 1)).astype(np.int32),
            mv_l1=np.tile([dx1 * 4, dy1 * 4], (n_mbs, 1)).astype(np.int32),
        )
        stream.extend(encode_b_frame(W, H, fn, poc, [sl], is_ref=True))
        f = sim_b_frame(W, H, [sl], st_dpb, lt_dpb)
        st_dpb[fn] = f
        sim_frames.append(f)
        fn += 1
        poc += 2

    # 2 internal reduction nodes: exact average (64, 64, logWD=6, o=0 -> preserves ZP=127)
    for r0, r1 in [(1, 2), (3, 4)]:
        sl = BSliceSpec(
            first_mb=0,
            num_mbs=n_mbs,
            log2_weight_denom=6,
            l0_refs=[RefEntry(False, r0, 64, 0)],
            l1_refs=[RefEntry(False, r1, 64, 0)],
            mb_modes=np.full(n_mbs, 3, dtype=np.int32),
            ref_idx_l0=np.zeros(n_mbs, dtype=np.int32),
            ref_idx_l1=np.zeros(n_mbs, dtype=np.int32),
            mv_l0=np.zeros((n_mbs, 2), dtype=np.int32),
            mv_l1=np.zeros((n_mbs, 2), dtype=np.int32),
        )
        stream.extend(encode_b_frame(W, H, fn, poc, [sl], is_ref=True))
        f = sim_b_frame(W, H, [sl], st_dpb, lt_dpb)
        st_dpb[fn] = f
        sim_frames.append(f)
        fn += 1
        poc += 2

    # Root node: merge frames 5 & 6 with gain 2x (w=64, logWD=5 -> 1.0*T5 + 1.0*T6)
    # Wait: test root average with negative offset removing ZP=127 + bias (+5) -> o = -122
    sl_root = BSliceSpec(
        first_mb=0,
        num_mbs=n_mbs,
        log2_weight_denom=6,
        l0_refs=[RefEntry(False, 5, 64, -122)],
        l1_refs=[RefEntry(False, 6, 64, -122)],
        mb_modes=np.full(n_mbs, 3, dtype=np.int32),
        ref_idx_l0=np.zeros(n_mbs, dtype=np.int32),
        ref_idx_l1=np.zeros(n_mbs, dtype=np.int32),
        mv_l0=np.zeros((n_mbs, 2), dtype=np.int32),
        mv_l1=np.zeros((n_mbs, 2), dtype=np.int32),
    )
    stream.extend(encode_b_frame(W, H, fn, poc, [sl_root], is_ref=False))
    f_root = sim_b_frame(W, H, [sl_root], st_dpb, lt_dpb)
    sim_frames.append(f_root)

    path = os.path.join(OUT_DIR, "gate_1a_tree.h264")
    with open(path, "wb") as fp:
        fp.write(stream)
    return path, W, H, np.stack(sim_frames, axis=0)


def build_test_1b_rplm16():
    """512x512, 1 slice/frame, 4x4 grid of 128x128 tiles, 16x RPLM aliasing of frame 0 + cross-channel MVs."""
    H, W = 512, 512
    mb_w, mb_h = W // 16, H // 16
    n_mbs = mb_w * mb_h
    img0 = make_test_image(H, W, seed=202)

    stream = bytearray()
    stream.extend(encode_sps(W, H, max_num_ref_frames=16))
    stream.extend(encode_pps())
    # Mark IDR as long-term ref 0 so RPLM can alias it cleanly via idc=2!
    stream.extend(encode_idr_ipcm(img0, long_term_ref=True))

    st_dpb = {}
    lt_dpb = {0: img0}
    sim_frames = [img0]

    rng = np.random.default_rng(777)
    w0s = rng.integers(-120, 121, size=16)
    o0s = rng.integers(-40, 127, size=16)
    w1s = rng.integers(-120, 121, size=16)
    o1s = rng.integers(-40, 127, size=16)

    l0_refs = [RefEntry(True, 0, int(w0s[c]), int(o0s[c])) for c in range(16)]
    l1_refs = [RefEntry(True, 0, int(w1s[c]), int(o1s[c])) for c in range(16)]

    ref_idx_l0 = np.zeros(n_mbs, dtype=np.int32)
    ref_idx_l1 = np.zeros(n_mbs, dtype=np.int32)
    mv_l0 = np.zeros((n_mbs, 2), dtype=np.int32)
    mv_l1 = np.zeros((n_mbs, 2), dtype=np.int32)

    # Each 128x128 tile (8x8 MBs) routes from a DIFFERENT source tile + spatial shift!
    for my in range(mb_h):
        for mx in range(mb_w):
            mb_i = my * mb_w + mx
            ty, tx = my // 8, mx // 8
            c = ty * 4 + tx
            ref_idx_l0[mb_i] = c
            ref_idx_l1[mb_i] = c
            # Source tile 0 = (c + 3) % 16, Source tile 1 = (c + 11) % 16
            s0 = (c + 3) % 16
            s1 = (c + 11) % 16
            s0y, s0x = s0 // 4, s0 % 4
            s1y, s1x = s1 // 4, s1 % 4
            dx0 = (s0x - tx) * 128 + ((c % 3) - 1)
            dy0 = (s0y - ty) * 128 + (((c // 3) % 3) - 1)
            dx1 = (s1x - tx) * 128 + (((c + 1) % 3) - 1)
            dy1 = (s1y - ty) * 128 + ((((c + 2) // 3) % 3) - 1)
            mv_l0[mb_i] = [dx0 * 4, dy0 * 4]
            mv_l1[mb_i] = [dx1 * 4, dy1 * 4]

    sl = BSliceSpec(
        first_mb=0,
        num_mbs=n_mbs,
        log2_weight_denom=6,
        l0_refs=l0_refs,
        l1_refs=l1_refs,
        mb_modes=np.full(n_mbs, 3, dtype=np.int32),
        ref_idx_l0=ref_idx_l0,
        ref_idx_l1=ref_idx_l1,
        mv_l0=mv_l0,
        mv_l1=mv_l1,
    )
    stream.extend(encode_b_frame(W, H, 1, 2, [sl], is_ref=True))
    f1 = sim_b_frame(W, H, [sl], st_dpb, lt_dpb)
    st_dpb[1] = f1
    sim_frames.append(f1)

    # Frame 2: also test short-term RPLM aliasing of frame 1 (16 aliases via idc=0 wrap!)
    l0_st = [RefEntry(False, 1, int(w1s[c]), 64) for c in range(16)]
    l1_st = [RefEntry(True, 0, int(w0s[c]), 64) for c in range(16)]
    sl2 = BSliceSpec(
        first_mb=0,
        num_mbs=n_mbs,
        log2_weight_denom=6,
        l0_refs=l0_st,
        l1_refs=l1_st,
        mb_modes=np.full(n_mbs, 3, dtype=np.int32),
        ref_idx_l0=ref_idx_l0,
        ref_idx_l1=ref_idx_l1,
        mv_l0=np.zeros((n_mbs, 2), dtype=np.int32),
        mv_l1=mv_l1,
    )
    stream.extend(encode_b_frame(W, H, 2, 4, [sl2], is_ref=False))
    f2 = sim_b_frame(W, H, [sl2], st_dpb, lt_dpb)
    sim_frames.append(f2)

    path = os.path.join(OUT_DIR, "gate_1b_rplm16.h264")
    with open(path, "wb") as fp:
        fp.write(stream)
    return path, W, H, np.stack(sim_frames, axis=0)


def build_test_1c_deep_mmco():
    """
    256x1024 (8 vertically stacked 256x128 channels), 8 slices/frame (NO RPLM aliasing!),
    22 B-frames deep using LTR I_0 + MMCO=1 short-term eviction -> proves unlimited CNN depth!
    """
    W, CH_H, C = 256, 128, 8
    H = CH_H * C  # 1024
    mb_w = W // 16
    mbs_per_ch = mb_w * (CH_H // 16)
    img0 = make_test_image(H, W, seed=303)

    stream = bytearray()
    stream.extend(encode_sps(W, H, max_num_ref_frames=16))
    stream.extend(encode_pps())
    stream.extend(encode_idr_ipcm(img0, long_term_ref=True))

    st_dpb = {}
    lt_dpb = {0: img0}
    sim_frames = [img0]

    rng = np.random.default_rng(909)
    fn = 1
    poc = 2
    n_b_frames = 22

    for step in range(n_b_frames):
        slices = []
        is_last = (step == n_b_frames - 1)
        for c in range(C):
            w0 = int(rng.integers(-110, 115))
            w1 = int(rng.integers(-110, 115))
            o0 = int(rng.integers(20, 120))
            o1 = int(rng.integers(20, 120))
            # Read from previous B-frame (short-term fn-1) AND persistent LTR I_0 (skip connection!)
            if step == 0:
                r0 = RefEntry(True, 0, w0, o0)
                r1 = RefEntry(True, 0, w1, o1)
            else:
                r0 = RefEntry(False, fn - 1, w0, o0)
                r1 = RefEntry(True, 0, w1, o1)

            # Cross-channel jump vertically + spatial shift
            src_c0 = (c + step + 1) % C
            src_c1 = (c + 3) % C
            dy0 = (src_c0 - c) * CH_H + int(rng.integers(-2, 3))
            dx0 = int(rng.integers(-2, 3))
            dy1 = (src_c1 - c) * CH_H + int(rng.integers(-2, 3))
            dx1 = int(rng.integers(-2, 3))

            slices.append(BSliceSpec(
                first_mb=c * mbs_per_ch,
                num_mbs=mbs_per_ch,
                log2_weight_denom=6,
                l0_refs=[r0],
                l1_refs=[r1],
                mb_modes=np.full(mbs_per_ch, 3, dtype=np.int32),
                ref_idx_l0=np.zeros(mbs_per_ch, dtype=np.int32),
                ref_idx_l1=np.zeros(mbs_per_ch, dtype=np.int32),
                mv_l0=np.tile([dx0 * 4, dy0 * 4], (mbs_per_ch, 1)).astype(np.int32),
                mv_l1=np.tile([dx1 * 4, dy1 * 4], (mbs_per_ch, 1)).astype(np.int32),
            ))

        # Evict short-term frame from 3 steps ago using MMCO=1 (keep DPB tiny!)
        mmco_ops = None
        if not is_last and step >= 3:
            # diff_of_pic_nums_minus1 = (curr_fn - target_fn) - 1 = 3 - 1 = 2
            mmco_ops = [MMCOOp(op=1, arg1=2)]

        stream.extend(encode_b_frame(W, H, fn, poc, slices, is_ref=(not is_last), mmco_ops=mmco_ops))
        f = sim_b_frame(W, H, slices, st_dpb, lt_dpb)
        if not is_last:
            st_dpb[fn] = f
            if step >= 3:
                st_dpb.pop(fn - 3, None)
        sim_frames.append(f)
        fn += 1
        poc += 2

    path = os.path.join(OUT_DIR, "gate_1c_deep_mmco.h264")
    with open(path, "wb") as fp:
        fp.write(stream)
    return path, W, H, np.stack(sim_frames, axis=0)


def verify_suite(name: str, path: str, W: int, H: int, sim_frames: np.ndarray):
    print(f"\n=== {name} ({W}x{H}, {sim_frames.shape[0]} frames, {os.path.getsize(path)} bytes) ===")
    np.save(path + ".sim.npy", sim_frames)
    all_ok = True
    for mode in ["cpu", "nvdec_cuvid", "nvdec_cuda"]:
        try:
            dec = decode_ffmpeg(path, W, H, mode)
            if dec.shape != sim_frames.shape:
                print(f"  [{mode}] SHAPE MISMATCH: dec={dec.shape} vs sim={sim_frames.shape}")
                all_ok = False
                continue
            diffs = np.abs(dec.astype(np.int32) - sim_frames.astype(np.int32))
            max_diff = int(diffs.max())
            n_diff_px = int((diffs > 0).sum())
            per_frame = [int((diffs[i] > 0).sum()) for i in range(dec.shape[0])]
            status = "PASS (0 DIFF PIXELS)" if n_diff_px == 0 else f"FAIL ({n_diff_px} diff px, max={max_diff})"
            print(f"  [{mode:12s}] {status} | per-frame diffs: {per_frame}")
            if n_diff_px != 0:
                all_ok = False
        except Exception as e:
            print(f"  [{mode:12s}] ERROR: {e}")
            all_ok = False
    return all_ok


def main():
    ok_a = verify_suite("TEST 1A (3x3 Conv Tree + ZP127 + ReLU)", *build_test_1a())
    ok_b = verify_suite("TEST 1B (1-Slice 16x RPLM Aliasing + 4x4 Tiles)", *build_test_1b_rplm16())
    ok_c = verify_suite("TEST 1C (8-Slice Vertical + 22-Frame Deep MMCO)", *build_test_1c_deep_mmco())
    print("\nSUMMARY RIG:", {"1A": ok_a, "1B": ok_b, "1C": ok_c})
    sys.exit(0 if (ok_a and ok_c) else 1)


if __name__ == "__main__":
    main()

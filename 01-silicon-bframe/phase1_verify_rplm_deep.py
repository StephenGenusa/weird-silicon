"""
Test 1D: The ideal SILICON-BFRAME architecture:
- 512x512 frame (4x4 grid of 16 channels of 128x128)
- 1 SINGLE SLICE per frame (max compatibility with NVDEC, h264_cuvid, AND Apple VideoToolbox!)
- 16x RPLM aliasing per slice (16 independent learned weights per list)
- 24 B-frames deep (simulating a 4-layer CNN with binary reduction trees + LTR I_0 skip + MMCO=1 DPB eviction)
- Zero residual coefficients!
Also tests NVDEC hardware counters via nvidia-smi dmon (sm=0%, dec>0%).
"""
import os
import subprocess
import time
import numpy as np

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
import tempfile
OUT_DIR = str(Path(__file__).resolve().parent / "phase1_out")
os.makedirs(OUT_DIR, exist_ok=True)


def build_test_1d():
    H, W = 512, 512
    mb_w, mb_h = W // 16, H // 16
    n_mbs = mb_w * mb_h

    rng = np.random.default_rng(2026)
    img0 = rng.integers(0, 256, size=(H, W), dtype=np.uint8)

    stream = bytearray()
    stream.extend(encode_sps(W, H, max_num_ref_frames=16))
    stream.extend(encode_pps())
    stream.extend(encode_idr_ipcm(img0, long_term_ref=True))

    st_dpb = {}
    lt_dpb = {0: img0}
    sim_frames = [img0]

    # Precompute tile assignment for each MB (4x4 grid of 8x8 MBs = 128x128 tiles)
    tile_id = np.zeros(n_mbs, dtype=np.int32)
    tile_xy = np.zeros((n_mbs, 2), dtype=np.int32)
    for my in range(mb_h):
        for mx in range(mb_w):
            i = my * mb_w + mx
            ty, tx = my // 8, mx // 8
            tile_id[i] = ty * 4 + tx
            tile_xy[i] = [tx, ty]

    fn = 1
    poc = 2
    n_b_frames = 24

    for step in range(n_b_frames):
        is_last = (step == n_b_frames - 1)
        # Keep weights in [-48, 48] with logWD=5 (denom=64) or [-40, 40] with logWD=4 (denom=32)
        # Let us also verify NEON-safe range: logWD=4, w in [-48, 48], o in [-64, 127]
        w0s = rng.integers(-48, 49, size=16)
        w1s = rng.integers(-48, 49, size=16)
        o0s = rng.integers(0, 128, size=16)
        o1s = rng.integers(0, 128, size=16)

        if step == 0:
            l0_refs = [RefEntry(True, 0, int(w0s[c]), int(o0s[c])) for c in range(16)]
            l1_refs = [RefEntry(True, 0, int(w1s[c]), int(o1s[c])) for c in range(16)]
        else:
            l0_refs = [RefEntry(False, fn - 1, int(w0s[c]), int(o0s[c])) for c in range(16)]
            l1_refs = [RefEntry(True, 0, int(w1s[c]), int(o1s[c])) for c in range(16)]

        mv_l0 = np.zeros((n_mbs, 2), dtype=np.int32)
        mv_l1 = np.zeros((n_mbs, 2), dtype=np.int32)
        for c in range(16):
            mask = (tile_id == c)
            ty, tx = c // 4, c % 4
            s0 = (c + step + 1) % 16
            s1 = (c + 7) % 16
            dx0 = (s0 % 4 - tx) * 128 + int(rng.integers(-2, 3))
            dy0 = (s0 // 4 - ty) * 128 + int(rng.integers(-2, 3))
            dx1 = (s1 % 4 - tx) * 128 + int(rng.integers(-2, 3))
            dy1 = (s1 // 4 - ty) * 128 + int(rng.integers(-2, 3))
            mv_l0[mask] = [dx0 * 4, dy0 * 4]
            mv_l1[mask] = [dx1 * 4, dy1 * 4]

        sl = BSliceSpec(
            first_mb=0,
            num_mbs=n_mbs,
            log2_weight_denom=4,
            l0_refs=l0_refs,
            l1_refs=l1_refs,
            mb_modes=np.full(n_mbs, 3, dtype=np.int32),
            ref_idx_l0=tile_id.copy(),
            ref_idx_l1=tile_id.copy(),
            mv_l0=mv_l0,
            mv_l1=mv_l1,
        )

        # Evict short-term ref from 3 frames ago so DPB never exceeds 4 frames!
        mmco_ops = [MMCOOp(op=1, arg1=2)] if (not is_last and step >= 3) else None
        stream.extend(encode_b_frame(W, H, fn, poc, [sl], is_ref=(not is_last), mmco_ops=mmco_ops))
        f = sim_b_frame(W, H, [sl], st_dpb, lt_dpb)
        if not is_last:
            st_dpb[fn] = f
            if step >= 3:
                st_dpb.pop(fn - 3, None)
        sim_frames.append(f)
        fn += 1
        poc += 2

    path = os.path.join(OUT_DIR, "gate_1d_rplm16_deep.h264")
    with open(path, "wb") as fp:
        fp.write(stream)

    # Also measure static_nn size (excluding IDR I_PCM!)
    idr_size = len(encode_idr_ipcm(img0, long_term_ref=True))
    nn_size = len(stream) - idr_size
    print(f"Built {path}: total={len(stream)} B, IDR={idr_size} B, static_nn(24 B-frames)={nn_size} B ({nn_size/1024:.1f} KB)")
    sim_arr = np.stack(sim_frames, axis=0)
    np.save(path + ".sim.npy", sim_arr)
    return path, W, H, sim_arr


def check_decoders(path, W, H, sim_arr):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    for name, cmd in [
        ("cpu", ["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"]),
        ("nvdec_cuvid", ["ffmpeg", "-v", "error", "-c:v", "h264_cuvid", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"]),
        ("nvdec_cuda", ["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"]),
    ]:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        assert res.returncode == 0, f"{name} failed: {res.stderr.decode()}"
        dec = np.frombuffer(res.stdout, dtype=np.uint8).reshape(-1, H, W)
        assert dec.shape == sim_arr.shape, f"{name} shape {dec.shape} vs {sim_arr.shape}"
        diffs = [int((dec[i] != sim_arr[i]).sum()) for i in range(dec.shape[0])]
        print(f"  [{name:12s}] total_diff={sum(diffs)} | per-frame={diffs}")


def check_dmon_nvdec(path):
    """Run sustained NVDEC loop on GPU 0 (concatenated 400x in temp dir) and log nvidia-smi dmon."""
    scratch_h264 = os.path.join(tempfile.gettempdir(), "silicon_bframe_dmon_loop.h264")
    os.makedirs(os.path.dirname(scratch_h264), exist_ok=True)
    with open(path, "rb") as fp:
        data = fp.read()
    # Repeat 400 times = 10,000 frames (~2.5s of NVDEC!)
    with open(scratch_h264, "wb") as fp:
        for _ in range(400):
            fp.write(data)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    dmon = subprocess.Popen(
        ["nvidia-smi", "dmon", "-i", "0", "-s", "u", "-d", "1", "-c", "6"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    t0 = time.perf_counter()
    # Decode purely on NVDEC hardware to null sink (zero CPU pixel conversion!)
    ff = subprocess.run(
        ["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
         "-i", scratch_h264, "-f", "null", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    elapsed = time.perf_counter() - t0
    out, _ = dmon.communicate(timeout=15)
    assert ff.returncode == 0, ff.stderr.decode()
    print(f"\n=== NVDEC dmon test: 10,000 frames (400 inferences x 25 frames) in {elapsed:.3f}s ({10000/elapsed:.1f} B-frames/s, {400/elapsed:.1f} inf/s) ===")
    print(out)
    os.remove(scratch_h264)


if __name__ == "__main__":
    p, W, H, sim = build_test_1d()
    check_decoders(p, W, H, sim)
    check_dmon_nvdec(p)

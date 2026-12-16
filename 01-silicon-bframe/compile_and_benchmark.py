"""
Compile trained SiliconResNet32 into static_nn.h264, audit 0 residual coefficients,
verify bit-exactness across PyTorch / Simulator / CPU FFmpeg / NVDEC FFmpeg / Direct libnvcuvid,
save Kodak24 visual outputs, and run the 3-way GPU 0 SM-saturation + NVDEC benchmark.
Strictly uses CUDA_VISIBLE_DEVICES=0.
"""
import glob
import json
import os
import subprocess
import sys
import threading
import time
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter
import torch

from h264_codec import encode_idr_ipcm
from silicon_resnet32 import (
    SiliconResNet32,
    pack_rgb_to_canvas,
    unpack_canvas_to_rgb,
    compile_resnet32_h264,
    simulate_resnet32_plan,
)
from audit_zero_residual import audit_h264
from train_resnet32 import load_kodak24, calc_psnr, calc_ssim_rgb

from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
RUN_DIR = os.environ.get("SILICON_BFRAME_RUN_DIR", str(BASE_DIR / "runs" / "resnet32"))
OUT_DIR = os.environ.get("SILICON_BFRAME_OUT_DIR", str(BASE_DIR / "deliverables"))
SCRATCH = os.environ.get("SILICON_BFRAME_SCRATCH", str(BASE_DIR / "scratch"))
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SCRATCH, exist_ok=True)


def run_sm_gemm_loop(duration_sec: float, results: dict, key: str):
    """Sustain 99-100% SM & Tensor Core saturation on GPU 0 using FP16 GEMM (Qwen-scale 4096x4096)."""
    device = torch.device("cuda:0")
    N = 4096
    A = torch.randn((N, N), device=device, dtype=torch.float16)
    B = torch.randn((N, N), device=device, dtype=torch.float16)
    C_out = torch.empty((N, N), device=device, dtype=torch.float16)
    # Warmup
    for _ in range(20):
        torch.mm(A, B, out=C_out)
    torch.cuda.synchronize()

    iters = 0
    t0 = time.perf_counter()
    t_end = t0 + duration_sec
    while time.perf_counter() < t_end:
        for _ in range(10):
            torch.mm(A, B, out=C_out)
        torch.cuda.synchronize()
        iters += 10
    elapsed = time.perf_counter() - t0
    flops_per_mm = 2.0 * (N ** 3)
    tflops = (iters * flops_per_mm) / elapsed / 1e12
    results[key] = {
        "iters": iters,
        "elapsed_sec": elapsed,
        "gemm_per_sec": iters / elapsed,
        "tflops_fp16": tflops,
    }
    del A, B, C_out
    torch.cuda.empty_cache()


def run_dmon_capture(duration_sec: int) -> list:
    proc = subprocess.run(
        ["nvidia-smi", "dmon", "-i", "0", "-s", "u", "-d", "1", "-c", str(duration_sec)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    rows = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 5:
            rows.append({
                "gpu": int(parts[0]),
                "sm": int(parts[1]),
                "mem": int(parts[2]),
                "enc": int(parts[3]),
                "dec": int(parts[4]),
            })
    return rows


def parse_nvdec_line(stdout: str) -> dict:
    info = {}
    for tok in stdout.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            v_clean = v.rstrip("s")
            try:
                info[k] = float(v_clean) if "." in v_clean else int(v_clean)
            except ValueError:
                info[k] = v
    return info


def main():
    ckpt = os.path.join(RUN_DIR, "best_resnet32.pt")
    assert os.path.exists(ckpt), f"Missing checkpoint {ckpt}"

    model = SiliconResNet32().cuda().eval()
    model.load_state_dict(torch.load(ckpt, map_location="cuda"))

    # Inspect size at multiple tile resolutions (128, 192, 256)
    size_table = {}
    for tile in [128, 192, 256]:
        sps_pps, static_b, plan = compile_resnet32_h264(model, tile_h=tile, tile_w=tile)
        size_table[f"tile_{tile}"] = {
            "canvas": f"{6*tile}x{2*tile}",
            "interior_rgb": f"{tile-32}x{tile-32}",
            "sps_pps_bytes": len(sps_pps),
            "static_nn_bytes": len(static_b),
            "b_frames": len(plan),
        }
        print(f"Compiled tile={tile} ({6*tile}x{2*tile}): static_nn = {len(static_b):,} B ({len(static_b)/1024:.1f} KB), {len(plan)} B-frames")

    # Primary flagship deliverable: 256x256 tiles (1536x512 canvas, sharp 224x224 RGB!)
    TILE = 256
    W, H = 6 * TILE, 2 * TILE
    sps_pps, static_nn_bytes, plan = compile_resnet32_h264(model, tile_h=TILE, tile_w=TILE)

    # Save standalone static_nn.h264 (SPS+PPS+32 B-frames, 0 residual coeffs!)
    static_nn_path = os.path.join(OUT_DIR, "static_nn.h264")
    with open(static_nn_path, "wb") as fp:
        fp.write(sps_pps + static_nn_bytes)

    # Also save compact 128x128 variant for reference
    sps_128, static_128, _ = compile_resnet32_h264(model, tile_h=128, tile_w=128)
    with open(os.path.join(OUT_DIR, "static_nn_128tile.h264"), "wb") as fp:
        fp.write(sps_128 + static_128)

    # Load Kodak24 & generate test sample bitstream (kodim23 parrots - vibrant test scene)
    kodak = load_kodak24(crop_size=224)
    # Pick kodim23 (parrots, idx 22) as flagship verification image
    sample_name, sample_clean, sample_noisy = kodak[22]
    canvas0 = pack_rgb_to_canvas(sample_noisy, tile_h=TILE, tile_w=TILE, pad_px=16)
    sample_full_path = os.path.join(OUT_DIR, "sample_kodim23_full.h264")
    with open(sample_full_path, "wb") as fp:
        fp.write(sps_pps + encode_idr_ipcm(canvas0, long_term_ref=True) + static_nn_bytes)

    # 1. Standalone Zero-Residual Audit
    print("\n=== Auditing Bitstream for 0 Residual Coefficients ===")
    audit_rep = audit_h264(sample_full_path)
    print(json.dumps({
        "static_nn_b_bytes": audit_rep["static_nn_b_bytes"],
        "b_slices": audit_rep["b_slices"],
        "total_b_macroblocks_parsed": audit_rep["total_b_macroblocks_parsed"],
        "nonzero_cbp_macroblocks": audit_rep["nonzero_cbp_macroblocks"],
        "total_residual_coefficients": audit_rep["total_residual_coefficients"],
        "deblocking_disabled_all_slices": audit_rep["deblocking_disabled_all_slices"],
        "weight_entries_total": audit_rep["weight_entries_total"],
        "negative_weights": audit_rep["negative_weights"],
        "weight_range": audit_rep["weight_range"],
        "offset_range": audit_rep["offset_range"],
    }, indent=2))
    assert audit_rep["total_residual_coefficients"] == 0

    # 2. Exact Bit-for-Bit Verification on Rig
    print("\n=== Verifying Bit-Exactness (PyTorch vs H.264 Sim vs CPU FFmpeg vs NVDEC FFmpeg vs Direct libnvcuvid) ===")
    sim_frames = simulate_resnet32_plan(canvas0, plan)
    np.save(os.path.join(OUT_DIR, "sample_kodim23_sim_last.npy"), sim_frames[-1])
    np.save(os.path.join(OUT_DIR, "sample_kodim23_sim_all.npy"), sim_frames)

    # PyTorch exact interior check
    npad = np.pad(sample_noisy, ((16, 16), (16, 16), (0, 0)), mode="edge")
    x_t = torch.from_numpy(npad.transpose(2, 0, 1)[None].astype(np.float32)).cuda()
    with torch.no_grad():
        y_pt = model(x_t, quantize=True, leaky=0.0)[0, :, 16:-16, 16:-16].cpu().numpy().transpose(1, 2, 0).astype(np.uint8)
    y_sim = unpack_canvas_to_rgb(sim_frames[-1], tile_h=TILE, tile_w=TILE, crop_px=16)
    diff_pt_sim = int((y_pt != y_sim).sum())

    # CPU FFmpeg
    res_cpu = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", sample_full_path, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    assert res_cpu.returncode == 0, res_cpu.stderr.decode()
    dec_cpu = np.frombuffer(res_cpu.stdout, dtype=np.uint8).reshape(-1, H, W)
    diff_cpu = int((dec_cpu != sim_frames).sum())

    # NVDEC FFmpeg (-threads 1 -hwaccel cuda)
    res_nvff = subprocess.run(
        ["ffmpeg", "-v", "error", "-threads", "1", "-hwaccel", "cuda", "-i", sample_full_path, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    assert res_nvff.returncode == 0, res_nvff.stderr.decode()
    dec_nvff = np.frombuffer(res_nvff.stdout, dtype=np.uint8).reshape(-1, H, W)
    diff_nvff = int((dec_nvff != sim_frames).sum())

    # Direct libnvcuvid C++ runner
    raw_cuvid = os.path.join(SCRATCH, "cuvid_verify_all.raw")
    res_cuv = subprocess.run(
        ["./nvdec_nn_runner", sample_full_path, "1", "--frames-per-inf", "33", "--dump-all", raw_cuvid],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    assert res_cuv.returncode == 0, res_cuv.stderr
    dec_cuv = np.fromfile(raw_cuvid, dtype=np.uint8).reshape(-1, H, W)
    diff_cuv = int((dec_cuv != sim_frames).sum())
    os.remove(raw_cuvid)

    bit_exact = {
        "total_pixels_33frames": int(sim_frames.size),
        "interior_rgb_pixels": int(y_sim.size),
        "diff_pytorch_vs_sim_interior": diff_pt_sim,
        "diff_cpu_ffmpeg_vs_sim_all33": diff_cpu,
        "diff_nvdec_ffmpeg_vs_sim_all33": diff_nvff,
        "diff_nvdec_direct_vs_sim_all33": diff_cuv,
    }
    print(json.dumps(bit_exact, indent=2))
    assert all(v == 0 for k, v in bit_exact.items() if k.startswith("diff_"))

    # 3. Save Kodak24 visual showcase strip (kodim23, kodim07, kodim19, kodim05) for visual inspection!
    showcase_indices = [22, 6, 18, 4, 20, 14]
    per_img_metrics = []
    for idx, (fname, clean, noisy) in enumerate(kodak):
        npad = np.pad(noisy, ((16, 16), (16, 16), (0, 0)), mode="edge")
        x_t = torch.from_numpy(npad.transpose(2, 0, 1)[None].astype(np.float32)).cuda()
        with torch.no_grad():
            pred = model(x_t, quantize=True, leaky=0.0)[0, :, 16:-16, 16:-16].cpu().numpy().transpose(1, 2, 0).astype(np.uint8)
        gauss = np.clip(np.round(np.stack([gaussian_filter(noisy[:, :, c].astype(np.float32), sigma=2.0) for c in range(3)], axis=2)), 0, 255).astype(np.uint8)
        med = np.stack([median_filter(noisy[:, :, c], size=3) for c in range(3)], axis=2)
        p_noisy, p_gauss, p_med, p_ours = calc_psnr(noisy, clean), calc_psnr(gauss, clean), calc_psnr(med, clean), calc_psnr(pred, clean)
        s_ours = calc_ssim_rgb(pred, clean)
        per_img_metrics.append({"file": fname, "noisy": p_noisy, "gauss": p_gauss, "median": p_med, "ours": p_ours, "ssim_ours": s_ours})
        if idx in showcase_indices:
            strip = np.concatenate([noisy, gauss, med, pred, clean], axis=1)
            Image.fromarray(strip).save(os.path.join(OUT_DIR, f"compare_{fname}"))

    # Free PyTorch model VRAM before pure NVDEC benchmark!
    del model
    torch.cuda.empty_cache()

    # 4. 3-Way Hardware Benchmark on RTX 3090 GPU 0!
    print("\n=== Running 3-Way GPU 0 Hardware Benchmark (SM-Only vs NVDEC-Only vs Concurrent 100% SM + NVDEC) ===")
    bench = {}

    # 4A. NVDEC-Only (Direct libnvcuvid.so, 0% SM!) for 600 inferences (~19,800 frames -> ~10s)
    # First measure quick 30-inf run to calibrate exact ~10s repeat count
    cal = subprocess.run(["./nvdec_nn_runner", sample_full_path, "30", "--frames-per-inf", "33"], stdout=subprocess.PIPE, text=True)
    cal_info = parse_nvdec_line(cal.stdout)
    reps_10s = max(100, int(cal_info.get("inf_fps", 50.0) * 10.0))
    print(f"Calibrated NVDEC direct (1536x512, 33f): {cal_info.get('inf_fps', 0):.1f} inf/s -> using {reps_10s} reps for ~10s run")

    dmon_b = {}
    def cap_dmon(target_dict, key, secs):
        target_dict[key] = run_dmon_capture(secs)

    t_dm = threading.Thread(target=cap_dmon, args=(dmon_b, "nvdec_only", 11))
    t_dm.start()
    time.sleep(0.5)
    r_nv = subprocess.run(["./nvdec_nn_runner", sample_full_path, str(reps_10s), "--frames-per-inf", "33"], stdout=subprocess.PIPE, text=True)
    t_dm.join()
    bench["nvdec_only_256tile"] = parse_nvdec_line(r_nv.stdout)
    bench["dmon_nvdec_only"] = dmon_b["nvdec_only"]
    print("NVDEC-ONLY (256tile):", r_nv.stdout.strip())
    print("  dmon sm:", [r["sm"] for r in dmon_b["nvdec_only"]], "| dec:", [r["dec"] for r in dmon_b["nvdec_only"]])

    # Also measure 128x128 tile (768x256 canvas) NVDEC throughput!
    sample_128_path = os.path.join(SCRATCH, "sample_128tile.h264")
    c128 = pack_rgb_to_canvas(sample_noisy[:96, :96], tile_h=128, tile_w=128, pad_px=16)
    with open(sample_128_path, "wb") as fp:
        fp.write(sps_128 + encode_idr_ipcm(c128, long_term_ref=True) + static_128)
    r_nv128 = subprocess.run(["./nvdec_nn_runner", sample_128_path, "400", "--frames-per-inf", "33"], stdout=subprocess.PIPE, text=True)
    bench["nvdec_only_128tile"] = parse_nvdec_line(r_nv128.stdout)
    print("NVDEC-ONLY (128tile):", r_nv128.stdout.strip())
    os.remove(sample_128_path)

    # 4B. Heavy SM FP16 GEMM ONLY (10 seconds, NVDEC OFF)
    sm_res = {}
    t_dm = threading.Thread(target=cap_dmon, args=(dmon_b, "sm_only", 11))
    t_dm.start()
    time.sleep(0.5)
    run_sm_gemm_loop(10.0, sm_res, "sm_only")
    t_dm.join()
    bench["sm_only"] = sm_res["sm_only"]
    bench["dmon_sm_only"] = dmon_b["sm_only"]
    print(f"SM-ONLY: {sm_res['sm_only']['tflops_fp16']:.2f} TFLOPS ({sm_res['sm_only']['gemm_per_sec']:.1f} GEMM/s)")
    print("  dmon sm:", [r["sm"] for r in dmon_b["sm_only"]], "| dec:", [r["dec"] for r in dmon_b["sm_only"]])

    # 4C. CONCURRENT: Heavy SM FP16 GEMM (10s) + NVDEC Running static_nn.h264 Simultaneously!
    nv_conc_out = {}
    def run_nv_conc():
        r = subprocess.run(["./nvdec_nn_runner", sample_full_path, str(reps_10s), "--frames-per-inf", "33"], stdout=subprocess.PIPE, text=True)
        nv_conc_out["stdout"] = r.stdout.strip()
        nv_conc_out["parsed"] = parse_nvdec_line(r.stdout)

    t_dm = threading.Thread(target=cap_dmon, args=(dmon_b, "concurrent", 12))
    t_nv = threading.Thread(target=run_nv_conc)
    t_dm.start()
    time.sleep(0.5)
    t_nv.start()
    run_sm_gemm_loop(10.0, sm_res, "concurrent")
    t_nv.join()
    t_dm.join()

    bench["sm_concurrent"] = sm_res["concurrent"]
    bench["nvdec_concurrent"] = nv_conc_out["parsed"]
    bench["dmon_concurrent"] = dmon_b["concurrent"]

    tflops_base = bench["sm_only"]["tflops_fp16"]
    tflops_conc = bench["sm_concurrent"]["tflops_fp16"]
    sm_delta_pct = (tflops_conc - tflops_base) / tflops_base * 100.0
    bench["sm_throughput_delta_pct"] = sm_delta_pct

    print(f"CONCURRENT SM: {tflops_conc:.2f} TFLOPS (delta = {sm_delta_pct:+.2f}%)")
    print(f"CONCURRENT NVDEC: {nv_conc_out['stdout']}")
    print("  dmon sm:", [r["sm"] for r in dmon_b["concurrent"]], "| dec:", [r["dec"] for r in dmon_b["concurrent"]])

    summary = {
        "sizes": size_table,
        "audit": audit_rep,
        "bit_exact_rig": bit_exact,
        "kodak24_per_image": per_img_metrics,
        "benchmark": bench,
    }
    with open(os.path.join(OUT_DIR, "benchmark_summary.json"), "w") as fp:
        json.dump(summary, fp, indent=2)
    print("\nSaved full benchmark_summary.json cleanly!")


if __name__ == "__main__":
    main()

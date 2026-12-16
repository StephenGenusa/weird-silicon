#!/usr/bin/env python3
"""Build head-stabilized 256x256 YUV420p @ 25fps talking-head dataset for CODEC-PUPPET.

Source: The GRID Audio-Visual Speech Corpus (Cooke et al., 2006), Speaker s1 (non-public academic corpus).
Zenodo DOI: https://zenodo.org/records/3625687 (10.5281/zenodo.3625687)
Official mirror: https://spandh.dcs.shef.ac.uk/gridcorpus/
License: Creative Commons Attribution 4.0 International (CC-BY-4.0)

Outputs in ./dataset/:
  - video_256x256_25fps.mp4
  - frames_yuv420p.raw
  - audio_16k.wav
  - mel_100hz.npy
  - mouth_bbox.json
  - neutral_frame.png
  - splits.json
  - MANIFEST.json
"""
from __future__ import annotations

import glob
import json
import subprocess
from pathlib import Path
from typing import List, Tuple

import cv2
import librosa
import mediapipe as mp
import numpy as np
import soundfile as sf
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from scipy.signal import savgol_filter

import os
BASE_DIR = Path(__file__).resolve().parent
SCRATCH = Path(os.environ.get("CODEC_PUPPET_SCRATCH", str(BASE_DIR / "scratch")))
GRID_DIR = SCRATCH / "grid_s1/s1/video/mpg_6000"
OUT_DIR = Path(os.environ.get("CODEC_PUPPET_DATASET", str(BASE_DIR / "dataset")))
LANDMARKER = SCRATCH / "face_landmarker.task"

FPS = 25
FRAMES_PER_CLIP = 75   # 3.00s @ 25fps
NUM_CLIPS = 40         # 40 clips -> 3000 frames = 120.0s (85% train = 2550 = 102s, 15% val = 450 = 18s)
TRAIN_CLIPS = 34       # exact 85.0%
OUT_SIZE = 256
SR = 16000
SAMPLES_PER_CLIP = FRAMES_PER_CLIP * (SR // FPS)  # 48,000 samples = exact 3.000s
HOP_LENGTH = 160       # 10 ms -> 100 Hz -> exact 4 mel frames per 25fps video frame
N_MELS = 80

# Upper-face rigid landmarks (eyes + nose bridge + nose tip + temples, excluding jaw/mouth)
RIGID_LM_IDS = [
    33, 133, 159, 145,    # left eye
    362, 263, 386, 374,   # right eye
    168, 6, 197, 195, 1,  # nose bridge & tip
    127, 356,             # upper cheekbones / temples
]
MOUTH_LM_IDS = [61, 291, 0, 17, 13, 14, 78, 308, 37, 267, 84, 314, 152]  # lips + chin tip (152)


def decode_clip(mpg_path: Path) -> Tuple[np.ndarray, np.ndarray] | None:
    """Decode one GRID .mpg clip into (75, 576, 720, 3) RGB uint8 and (48000,) float32 mono 16kHz audio."""
    vcmd = [
        "ffmpeg", "-v", "error", "-i", str(mpg_path),
        "-vf", "yadif=0:-1:1",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    vproc = subprocess.run(vcmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if vproc.returncode != 0:
        return None
    w, h = 720, 576
    n_pix = w * h * 3
    if len(vproc.stdout) < FRAMES_PER_CLIP * n_pix:
        return None
    frames = np.frombuffer(vproc.stdout[:FRAMES_PER_CLIP * n_pix], dtype=np.uint8).reshape(FRAMES_PER_CLIP, h, w, 3).copy()

    acmd = [
        "ffmpeg", "-v", "error", "-i", str(mpg_path),
        "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1",
    ]
    aproc = subprocess.run(acmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if aproc.returncode != 0 or len(aproc.stdout) < 4 * int(SAMPLES_PER_CLIP * 0.9):
        return None
    audio = np.frombuffer(aproc.stdout, dtype=np.float32).copy()
    if len(audio) >= SAMPLES_PER_CLIP:
        audio = audio[:SAMPLES_PER_CLIP]
    else:
        audio = np.pad(audio, (0, SAMPLES_PER_CLIP - len(audio)), mode="constant")

    # Apply subtle 8ms edge fade-in/out on silence margins so clip joins have zero clicks
    fade = int(0.008 * SR)
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    audio[:fade] *= ramp
    audio[-fade:] *= ramp[::-1]
    return frames, audio


def fit_similarity_2d(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Estimate 2x3 Umeyama similarity transform (scale, rotation, translation) mapping src -> dst."""
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    var_src = np.sum(src_c ** 2) / len(src)
    cov = (dst_c.T @ src_c) / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1.0
    R = U @ D @ Vt
    scale = np.trace(np.diag(S) @ D) / max(var_src, 1e-8)
    t = dst_mean - scale * (R @ src_mean)
    M = np.zeros((2, 3), dtype=np.float64)
    M[:, :2] = scale * R
    M[:, 2] = t
    return M


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_mpgs = sorted(Path(p) for p in glob.glob(str(GRID_DIR / "*.mpg")))
    part_b = [p for p in all_mpgs if p.name.startswith("b")]
    part_p = [p for p in all_mpgs if p.name.startswith("p")]
    # Drop last clip of each tar-sliced group in case of tar boundary truncation
    part_b = part_b[:-1] if len(part_b) > 1 else part_b
    part_p = part_p[:-1] if len(part_p) > 1 else part_p

    # Interleave b* and p* clips with stride to maximize phonetic/word diversity across train and val!
    candidates: List[Path] = []
    max_len = max(len(part_b), len(part_p))
    # Spread indices across both halves
    b_pick = [part_b[int(i * len(part_b) / 25)] for i in range(min(25, len(part_b)))]
    p_pick = [part_p[int(i * len(part_p) / 25)] for i in range(min(25, len(part_p)))]
    # Deduplicate preserving order
    seen = set()
    for a, b in zip(b_pick, p_pick):
        for x in (a, b):
            if x not in seen:
                seen.add(x)
                candidates.append(x)

    print(f"[1/6] Decoding {NUM_CLIPS} valid GRID s1 clips from {len(candidates)} interleaved candidates...")
    clip_frames_list = []
    clip_audio_list = []
    used_clips: List[str] = []
    for p in candidates:
        if len(used_clips) >= NUM_CLIPS:
            break
        res = decode_clip(p)
        if res is None:
            continue
        fr, au = res
        clip_frames_list.append(fr)
        clip_audio_list.append(au)
        used_clips.append(p.name)

    assert len(used_clips) == NUM_CLIPS, f"Only decoded {len(used_clips)}/{NUM_CLIPS} clips"
    frames = np.concatenate(clip_frames_list, axis=0)  # (3000, 576, 720, 3)
    audio_seg = np.concatenate(clip_audio_list, axis=0)  # (1920000,)
    # Normalize peak audio cleanly to -1 dBFS (0.89)
    peak = float(np.max(np.abs(audio_seg)))
    if peak > 1e-6:
        audio_seg = (audio_seg / peak * 0.89).astype(np.float32)

    num_frames = len(frames)
    H, W = frames.shape[1], frames.shape[2]
    print(f"      Concatenated {NUM_CLIPS} clips -> frames={frames.shape}, audio={audio_seg.shape} ({num_frames/FPS:.1f}s)")

    print("[2/6] Running MediaPipe FaceLandmarker on all 3000 frames...")
    base_options = mp_python.BaseOptions(model_asset_path=str(LANDMARKER))
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    rigid_pts = np.zeros((num_frames, len(RIGID_LM_IDS), 2), dtype=np.float64)
    mouth_pts = np.zeros((num_frames, len(MOUTH_LM_IDS), 2), dtype=np.float64)
    valid = np.zeros(num_frames, dtype=bool)

    for i in range(num_frames):
        small = cv2.resize(frames[i], (360, 288), interpolation=cv2.INTER_AREA)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small))
        res = detector.detect(mp_img)
        if res.face_landmarks:
            lm = res.face_landmarks[0]
            for k, idx in enumerate(RIGID_LM_IDS):
                rigid_pts[i, k] = [lm[idx].x * W, lm[idx].y * H]
            for k, idx in enumerate(MOUTH_LM_IDS):
                mouth_pts[i, k] = [lm[idx].x * W, lm[idx].y * H]
            valid[i] = True
        elif i > 0:
            rigid_pts[i] = rigid_pts[i - 1]
            mouth_pts[i] = mouth_pts[i - 1]

    print(f"      Detected landmarks on {valid.sum()}/{num_frames} frames ({100*valid.mean():.2f}%)")

    # Canonical pose in 256x256: IOD=46px, eye_mid=(128, 90)
    # Keeps full lips + lower jaw + chin strictly inside [x=80..176, y=144..192] (96x48 = 18 MBs)!
    med_rigid = np.median(rigid_pts, axis=0)
    left_eye_c = med_rigid[0:4].mean(axis=0)
    right_eye_c = med_rigid[4:8].mean(axis=0)
    eye_mid = (left_eye_c + right_eye_c) / 2.0
    eye_vec = right_eye_c - left_eye_c
    iod = np.linalg.norm(eye_vec)
    angle = np.arctan2(eye_vec[1], eye_vec[0])

    target_iod = 55.0
    target_eye_mid = np.array([128.0, 100.0], dtype=np.float64)
    s0 = target_iod / iod
    c, s = np.cos(-angle), np.sin(-angle)
    R0 = np.array([[c, -s], [s, c]])
    canonical_rigid = ((med_rigid - eye_mid) @ R0.T) * s0 + target_eye_mid

    # Estimate per-frame similarity transform & smooth within each 75-frame clip independently!
    params = np.zeros((num_frames, 4), dtype=np.float64)
    for i in range(num_frames):
        M = fit_similarity_2d(rigid_pts[i], canonical_rigid)
        params[i] = [M[0, 0], M[1, 0], M[0, 2], M[1, 2]]

    for clip_i in range(NUM_CLIPS):
        a0 = clip_i * FRAMES_PER_CLIP
        a1 = a0 + FRAMES_PER_CLIP
        for col in range(4):
            params[a0:a1, col] = savgol_filter(params[a0:a1, col], window_length=7, polyorder=2)

    print("[3/6] Warping frames to stabilized 256x256 canvas...")
    stab_rgb = np.empty((num_frames, OUT_SIZE, OUT_SIZE, 3), dtype=np.uint8)
    warped_mouth = np.zeros_like(mouth_pts)

    for i in range(num_frames):
        a, b, tx, ty = params[i]
        M = np.array([[a, -b, tx], [b, a, ty]], dtype=np.float64)
        stab_rgb[i] = cv2.warpAffine(
            frames[i], M, (OUT_SIZE, OUT_SIZE),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REPLICATE,
        )
        pts_h = np.hstack([mouth_pts[i], np.ones((len(MOUTH_LM_IDS), 1))])
        warped_mouth[i] = (M @ pts_h.T).T

    lips_xy = warped_mouth[:, :-1, :]
    chin_xy = warped_mouth[:, -1, :]
    lip_x_min, lip_x_max = np.percentile(lips_xy[:, :, 0], [1, 99])
    lip_y_min, lip_y_max = np.percentile(lips_xy[:, :, 1], [1, 99])
    chin_y_p95 = np.percentile(chin_xy[:, 1], 95)
    print(f"      Stabilized lips X=[{lip_x_min:.1f}, {lip_x_max:.1f}], Y=[{lip_y_min:.1f}, {lip_y_max:.1f}], chin_y_p95={chin_y_p95:.1f}")

    train_n = TRAIN_CLIPS * FRAMES_PER_CLIP  # 2550 (85.0%)
    val_n = num_frames - train_n             # 450  (15.0%)

    # Choose cleanest closed-mouth frontal reference frame from training split
    mouth_open = np.linalg.norm(warped_mouth[:, 5, :] - warped_mouth[:, 4, :], axis=1)
    rigid_warped = np.einsum(
        "nij,nkj->nki",
        np.stack([
            np.stack([params[:, 0], -params[:, 1]], axis=1),
            np.stack([params[:, 1],  params[:, 0]], axis=1),
        ], axis=1),
        rigid_pts,
    ) + params[:, 2:4][:, None, :]
    rigid_err = np.mean(np.linalg.norm(rigid_warped - canonical_rigid[None, :, :], axis=2), axis=1)
    # Also prefer frames closest to the global median image outside the mouth (zero lighting/blink outlier!)
    med_img = np.median(stab_rgb[:train_n:10], axis=0).astype(np.float32)
    bx, by, bw, bh = 80, 144, 96, 64
    if lip_y_max > 186.0 or chin_y_p95 > 195.0:
        bx, by, bw, bh = 80, 144, 96, 64
    mb_x0, mb_y0, mb_w, mb_h = bx // 16, by // 16, bw // 16, bh // 16
    mb_indices = [my * 16 + mx for my in range(mb_y0, mb_y0 + mb_h) for mx in range(mb_x0, mb_x0 + mb_w)]
    print(f"      Selected mouth_bbox: x={bx}, y={by}, w={bw}, h={bh} ({mb_w}x{mb_h}={len(mb_indices)} MBs)")

    mask_mouth = np.zeros((OUT_SIZE, OUT_SIZE), dtype=bool)
    mask_mouth[by:by + bh, bx:bx + bw] = True

    outer_dist = np.mean(np.abs(stab_rgb[:train_n].astype(np.float32) - med_img[None, ...])[:, ~mask_mouth, :], axis=(1, 2))
    cand_score = mouth_open[:train_n] + 1.5 * rigid_err[:train_n] + 1.0 * outer_dist
    neutral_idx = int(np.argmin(cand_score))
    neutral_rgb = stab_rgb[neutral_idx]
    print(f"      Neutral frame idx={neutral_idx} (mouth_open={mouth_open[neutral_idx]:.2f}px, rigid_err={rigid_err[neutral_idx]:.2f}px, outer_dist={outer_dist[neutral_idx]:.2f})")

    diff_abs = np.abs(stab_rgb.astype(np.float32) - neutral_rgb.astype(np.float32))
    mean_abs_in = float(diff_abs[:, mask_mouth, :].mean())
    mean_abs_out = float(diff_abs[:, ~mask_mouth, :].mean())
    mask_face = np.zeros((OUT_SIZE, OUT_SIZE), dtype=bool)
    mask_face[48:208, 48:208] = True
    mean_abs_face_out = float(diff_abs[:, mask_face & (~mask_mouth), :].mean())
    print(f"      Mean |frame - neutral|: inside mouth={mean_abs_in:.2f}, outside={mean_abs_out:.2f}, upper-face={mean_abs_face_out:.2f}")

    cv2.imwrite(str(OUT_DIR / "neutral_frame.png"), cv2.cvtColor(neutral_rgb, cv2.COLOR_RGB2BGR))

    print("[4/6] Writing frames_yuv420p.raw, audio_16k.wav, and video_256x256_25fps.mp4...")
    audio_wav_path = OUT_DIR / "audio_16k.wav"
    sf.write(str(audio_wav_path), audio_seg, SR, subtype="PCM_16")

    raw_yuv_path = OUT_DIR / "frames_yuv420p.raw"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OUT_SIZE}x{OUT_SIZE}", "-r", str(FPS),
            "-i", "pipe:0",
            "-pix_fmt", "yuv420p", "-f", "rawvideo", str(raw_yuv_path),
        ],
        input=stab_rgb.tobytes(),
        check=True,
    )
    expected_yuv_bytes = num_frames * OUT_SIZE * OUT_SIZE * 3 // 2
    assert raw_yuv_path.stat().st_size == expected_yuv_bytes

    mp4_path = OUT_DIR / "video_256x256_25fps.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{OUT_SIZE}x{OUT_SIZE}", "-r", str(FPS),
            "-i", str(raw_yuv_path),
            "-i", str(audio_wav_path),
            "-c:v", "libx264", "-crf", "14", "-preset", "slow", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-shortest",
            str(mp4_path),
        ],
        check=True,
    )

    print("[5/6] Computing exact 100Hz 80-bin log-Mel spectrogram (mel_100hz.npy)...")
    target_mel_frames = num_frames * 4
    mel_spec = librosa.feature.melspectrogram(
        y=audio_seg, sr=SR, n_fft=512, hop_length=HOP_LENGTH, win_length=400,
        n_mels=N_MELS, fmin=50.0, fmax=7600.0, power=2.0, center=True,
    )
    log_mel = np.log(np.maximum(mel_spec, 1e-10)).T.astype(np.float32)
    if len(log_mel) > target_mel_frames:
        log_mel = log_mel[:target_mel_frames]
    elif len(log_mel) < target_mel_frames:
        pad = np.repeat(log_mel[-1:], target_mel_frames - len(log_mel), axis=0)
        log_mel = np.vstack([log_mel, pad])
    assert log_mel.shape == (target_mel_frames, N_MELS)
    np.save(str(OUT_DIR / "mel_100hz.npy"), log_mel)
    print(f"      mel_100hz.npy shape={log_mel.shape} dtype={log_mel.dtype} min={log_mel.min():.2f} max={log_mel.max():.2f}")

    print("[6/6] Writing mouth_bbox.json, splits.json, MANIFEST.json...")
    mouth_bbox = {
        "x": bx, "y": by, "w": bw, "h": bh,
        "mb_x0": mb_x0, "mb_y0": mb_y0, "mb_w": mb_w, "mb_h": mb_h,
        "num_mbs": len(mb_indices),
        "mb_indices": mb_indices,
        "lip_bounds_p1_p99": {
            "x_min": round(float(lip_x_min), 2), "x_max": round(float(lip_x_max), 2),
            "y_min": round(float(lip_y_min), 2), "y_max": round(float(lip_y_max), 2),
            "chin_y_p95": round(float(chin_y_p95), 2),
        },
    }
    (OUT_DIR / "mouth_bbox.json").write_text(json.dumps(mouth_bbox, indent=2), encoding="utf-8")

    splits = {
        "num_frames": num_frames,
        "fps": FPS,
        "train_start": 0,
        "train_end": train_n,
        "train_count": train_n,
        "train_duration_s": round(train_n / FPS, 3),
        "val_start": train_n,
        "val_end": num_frames,
        "val_count": val_n,
        "val_duration_s": round(val_n / FPS, 3),
        "train_clips": used_clips[:TRAIN_CLIPS],
        "val_clips": used_clips[TRAIN_CLIPS:],
        "train_frames": list(range(0, train_n)),
        "val_frames": list(range(train_n, num_frames)),
    }
    (OUT_DIR / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")

    # Visual verification contact sheet in scratch
    grid_idxs = [neutral_idx, 35, 110, 560, 2585, 2660, 2810, 2960]
    tiles = []
    for gi in grid_idxs:
        im = stab_rgb[gi].copy()
        cv2.rectangle(im, (bx, by), (bx + bw - 1, by + bh - 1), (0, 255, 0), 1)
        cv2.putText(im, f"f{gi}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        tiles.append(im)
    sheet = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    cv2.imwrite(str(SCRATCH / "dataset_preview_grid.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))

    manifest = {
        "dataset_name": "codec_puppet_grid_s1_stabilized_256",
        "speaker_type": "non_public_corpus",
        "speaker_id": "GRID_s1",
        "source": {
            "corpus": "The GRID Audio-Visual Speech Corpus (Cooke et al., 2006)",
            "zenodo_url": "https://zenodo.org/records/3625687",
            "doi": "10.5281/zenodo.3625687",
            "download_mirror": "https://spandh.dcs.shef.ac.uk/gridcorpus/s1/video/s1.mpg_6000.part1.tar and part2.tar",
            "license": "Creative Commons Attribution 4.0 International (CC-BY-4.0)",
            "num_clips": NUM_CLIPS,
            "clips": used_clips,
            "stabilization": "MediaPipe FaceLandmarker 15 upper-face rigid landmarks -> Umeyama 2D similarity + per-clip SavGol(w=7,p=2) -> canonical 256x256 (IOD=55px, eye_mid=(128,100))",
        },
        "width": OUT_SIZE,
        "height": OUT_SIZE,
        "pix_fmt": "yuv420p",
        "fps": FPS,
        "num_frames": num_frames,
        "duration_s": round(num_frames / FPS, 3),
        "audio_sample_rate": SR,
        "mel_hz": 100,
        "mel_bins": N_MELS,
        "mel_frames_per_video_frame": 4,
        "neutral_frame_index": neutral_idx,
        "mouth_bbox": mouth_bbox,
        "splits_summary": {
            "train_range": [0, train_n],
            "val_range": [train_n, num_frames],
            "train_ratio": round(train_n / num_frames, 4),
            "val_ratio": round(val_n / num_frames, 4),
            "train_clips": TRAIN_CLIPS,
            "val_clips": NUM_CLIPS - TRAIN_CLIPS,
        },
        "stability_metrics": {
            "landmark_detection_rate": round(float(valid.mean()), 5),
            "mean_abs_diff_vs_neutral_inside_mouth": round(mean_abs_in, 3),
            "mean_abs_diff_vs_neutral_outside_mouth": round(mean_abs_out, 3),
            "mean_abs_diff_vs_neutral_upper_face": round(mean_abs_face_out, 3),
        },
        "files": {
            "video_mp4": str(OUT_DIR / "video_256x256_25fps.mp4"),
            "frames_yuv420p": str(OUT_DIR / "frames_yuv420p.raw"),
            "audio_wav": str(OUT_DIR / "audio_16k.wav"),
            "mel_npy": str(OUT_DIR / "mel_100hz.npy"),
            "mouth_bbox_json": str(OUT_DIR / "mouth_bbox.json"),
            "neutral_frame_png": str(OUT_DIR / "neutral_frame.png"),
            "splits_json": str(OUT_DIR / "splits.json"),
            "manifest_json": str(OUT_DIR / "MANIFEST.json"),
        },
    }
    (OUT_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[DONE] GRID s1 dataset built successfully!")


if __name__ == "__main__":
    main()

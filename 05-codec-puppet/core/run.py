"""Train, synthesize and measure the held-out tail. See README for split policy."""

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import avc
import model as m
from portrait import soften_padding
from render import dump, render

BASE = Path(__file__).resolve().parent.parent


def rect(b):
    lips = b.get("lip_bounds_p1_p99")
    if lips:
        cx = (lips["x_min"] + lips["x_max"]) / 2
        cy = (lips["y_min"] + lips["y_max"]) / 2
    else:
        cx = b["x"] + b["w"] / 2
        cy = b["y"] + b["h"] / 2
    x0 = round((cx - 48) / 16) * 16
    y0 = round((cy - 24) / 16) * 16
    mb = np.array([(y0 // 16 + j) * 16 + x0 // 16 + i for j in range(3) for i in range(6)])
    yy, xx = torch.meshgrid(
        torch.arange(48, device="cuda"), torch.arange(96, device="cuda"), indexing="ij"
    )
    mask = torch.exp(-0.5 * ((xx + x0 - cx) / 19) ** 2 - 0.5 * ((yy + y0 - cy) / 9) ** 2)
    return x0, y0, mb, mask


@torch.inference_mode()
def benchmark(net, x, mb, strength, similarity):
    result = {}
    codes = [avc.commands(mb, ids)[0] for ids in m.layout()]
    for dev in ("cpu", "cuda"):
        net = copy.deepcopy(net).to(dev)
        data = x.to(dev)
        sim = similarity.to(dev) if similarity is not None else None
        timings = []
        all_times = []
        h = None
        history = []
        for i in range(550):
            row = data[i % len(data)][None, None]
            if dev == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter_ns()
            scores, h = net(row, h)
            if dev == "cuda":
                torch.cuda.synchronize()
            mid = time.perf_counter_ns()
            history = (history + [scores[0, 0]])[-4:]
            k = int(m.smooth(torch.stack(history), strength, sim)[-1])
            avc.picture(i, codes[k])
            end = time.perf_counter_ns()
            if i >= 50:
                timings.append((mid - start) / 1e6)
                all_times.append((end - start) / 1e6)
        result[dev] = {
            "mean_ms": np.mean(timings),
            "median_ms": np.median(timings),
            "p95_ms": np.percentile(timings, 95),
            "with_smoothing_and_nal_mean_ms": np.mean(all_times),
        }
    return result


def score(y, ref, axis):
    pred = (y * axis).sum((1, 2))
    truth = (ref * axis).sum((1, 2))
    delta = y.diff(dim=0) - ref.diff(dim=0)
    res = {
        "mouth_psnr_y_db": float(-10 * (y - ref).square().mean().log10()),
        "mouth_ssim_y": float(m.ssim(y, ref).mean()),
        "articulation_corr": float(m.corr(pred, truth)),
        "articulation_mae": float((pred - truth).abs().mean()),
        "mouth_velocity_mae_y": float(delta.abs().mean() * 255),
        "articulation_velocity_mae": float((pred - truth).diff().abs().mean()),
        "mouth_motion_y": float(y.diff(dim=0).abs().mean() * 255),
        "static_fraction": float((y.diff(dim=0).abs().sum((1, 2)) == 0).float().mean()),
    }
    return res


def get_input(ds, synthetic):
    meta = json.loads((ds / "MANIFEST.json").read_text())
    assert (
        synthetic
        or meta.get("speaker_type", meta.get("source", {}).get("speaker_type"))
        == "non_public_corpus"
    )
    assert meta["fps"] == 25 and meta["width"] == meta["height"] == 256
    raw = np.memmap(ds / "frames_yuv420p.raw", mode="r", dtype=np.uint8).reshape(-1, avc.FRAME)
    mel = np.load(ds / "mel_100hz.npy")
    if mel.shape[0] == 80:
        mel = mel.T
    assert (
        len(raw) == meta["num_frames"]
        and mel.shape == (len(raw) * 4, 80)
        and np.isfinite(mel).all()
    )
    mel = torch.as_tensor(mel.reshape(-1, 4, 80), device="cuda", dtype=torch.float)
    start = meta["splits_summary"]["val_range"][0]
    n = int(start * 0.88)
    if "train_clips" in meta["splits_summary"]:
        count = meta["splits_summary"]["train_clips"]
        assert start % count == 0
        n = round(count * 0.88) * (start // count)
        clips = meta["source"]["clips"]
        assert len(clips) == len(set(clips)) and len(clips) * (start // count) == len(raw)
    assert 100 < n < start < len(raw) - 10
    mu = mel[:n].mean((0, 1))
    std = mel[:n].std((0, 1)).clamp_min(0.1)
    return meta, raw, (mel - mu) / std, mu, std, n, start


def train(ds, dst, steps=500, synthetic=False):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for training")
    assert not synthetic or dst.resolve() != (BASE / "outputs").resolve()
    torch.set_num_threads(1)
    torch.manual_seed(334)
    np.random.seed(334)
    meta, raw, mel, mu, std, n, start = get_input(ds, synthetic)
    x0, y0, mb, mask = rect(json.loads((ds / "mouth_bbox.json").read_text()))
    blocks = (
        torch.as_tensor(
            np.concatenate(
                [avc.blockify(raw[i : i + 256])[:, mb] for i in range(0, len(raw), 256)]
            ),
            device="cuda",
            dtype=torch.float,
        )
        / 255
    )
    neutral = int(meta.get("neutral_frame_index", 0))
    if not 0 <= neutral < n:
        neutral = int((blocks[:n] - blocks[:n].mean(0)).square().mean((1, 2)).argmin())
    grid_pad = meta.get("speaker_id") == "GRID_s1" and "IOD=46px" in meta["source"]["stabilization"]
    portrait = soften_padding(raw[neutral]) if grid_pad else avc.blockify(raw[neutral])[0]
    assert np.array_equal(portrait[mb], avc.blockify(raw[neutral])[0][mb])
    print("split", n, start, len(raw), "ROI", x0, y0, "neutral", neutral, flush=True)
    net, atlas, axis, labels, strength, step, similarity = m.fit(
        mel, blocks, mb, blocks[neutral], mask, n, start, steps
    )
    with torch.no_grad():
        X = m.window(mel[start:])
        logits = net(X[None])[0][0]
        preds = m.smooth(logits, strength, similarity)
        codes = atlas[m.layout()]

        # Same lookahead, Mel normalization, codebook, ROI and target labels.
        # Five nearest windows vote for a medoid class, tie broken by distance.
        def features(x):
            return x.view(-1, m.LOOK + 1, 4, 80).mean(2).flatten(1)

        dist, idx = torch.cdist(features(X), features(m.window(mel[:n]))).topk(5, largest=False)
        votes = (F.one_hot(labels[idx], m.K).float() / dist.clamp_min(1e-6)[..., None]).sum(1)
        knn = votes.argmax(-1)
        test = m.y_plane(blocks[start:])
        knn_smoothed = m.smooth((votes + 1e-6).log(), strength, similarity)

        def evaluate(ids):
            return score(m.y_plane(codes[ids]), test, axis)

        report = {
            "dataset": meta["dataset_name"],
            "train": [0, n],
            "validation": [n, start],
            "holdout": [start, len(raw)],
            "neutral_frame": neutral,
            "soften_replicated_padding_below_y192": grid_pad,
            "mouth_xywh": [x0, y0, 96, 48],
            "seed": 334,
            "steps": steps,
            "selected_step": step,
            "smoothing": strength,
            "affinity": similarity is not None,
            "lookahead_frames": m.LOOK,
            "params": sum(p.numel() for p in net.parameters()),
            "gpu": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "latency_ms_per_frame": benchmark(net, X, mb, strength, similarity),
            "knn5": evaluate(knn),
            "knn5_smoothed": evaluate(knn_smoothed),
            "neutral": score(m.y_plane(blocks[neutral]).expand_as(test), test, axis),
            "distinct_fields": len(preds.unique()),
            "ground_truth_motion_y": float(test.diff(dim=0).abs().mean() * 255),
        }
        a = (atlas * 255).round().byte().cpu().numpy()
        dst.mkdir(exist_ok=True, parents=True)
        torch.save(
            {
                "net": net.cpu().state_dict(),
                "mu": mu.cpu(),
                "std": std.cpu(),
                "atlas": torch.from_numpy(a),
                "mb": torch.from_numpy(mb),
                "portrait": torch.from_numpy(portrait),
                "strength": strength,
                "similarity": similarity.cpu() if similarity is not None else None,
            },
            dst / "puppet.pt",
        )
        frames, codec = render(
            dst, ds / "audio_16k.wav", start, mb, m.layout(), a, portrait, preds.cpu().tolist()
        )
        decoded = (
            torch.tensor(frames[:, :65536].reshape(-1, 256, 256), device="cuda", dtype=torch.float)
            / 255
        )
        truth = (
            torch.tensor(
                raw[start:, :65536].reshape(-1, 256, 256), device="cuda", dtype=torch.float
            )
            / 255
        )
        mouth = decoded[:, y0 : y0 + 48, x0 : x0 + 96]
        report.update(codec)
        report["gru"] = score(mouth, test, axis)
        report["full_psnr_y_db"] = float(-10 * (decoded - truth).square().mean().log10())
        report["full_ssim_y"] = float(m.ssim(decoded, truth).mean())
        report["shifted_400ms_articulation_corr"] = float(
            m.corr((mouth[:-10] * axis).sum((1, 2)), (test[10:] * axis).sum((1, 2)))
        )
        if "train_clips" in meta["splits_summary"]:
            length = start // meta["splits_summary"]["train_clips"]
            report["clip_metrics"] = []
            for offset in range(0, len(test), length):
                part = slice(offset, offset + length)
                report["clip_metrics"].append(
                    {
                        "clip": meta["source"]["clips"][(start + offset) // length],
                        "gru": score(mouth[part], test[part], axis),
                        "knn5": score(m.y_plane(codes[knn[part]]), test[part], axis),
                    }
                )
        gap_path = ds / "lip_gap.npy"
        if gap_path.exists():
            # Train-only ridge maps mouth pixels to measured lip opening.
            # The reference signal on holdout is the original landmark gap.
            gaps = torch.as_tensor(np.load(gap_path), device="cuda", dtype=torch.float).flatten()
            assert len(gaps) == len(raw) and torch.isfinite(gaps).all()

            def features_gap(y):
                return F.avg_pool2d((y * mask)[:, None], 3, 3).flatten(1)

            z = features_gap(m.y_plane(blocks[:n]))
            center = z.mean(0)
            z = z - center
            reg = z.T @ z
            ridge = 0.02 * reg.trace() / len(reg)
            beta = torch.linalg.solve(
                reg + ridge * torch.eye(len(reg), device="cuda"), z.T @ (gaps[:n] - gaps[:n].mean())
            )
            report["lip_gap"] = {}
            for name, y in [
                ("original_projection", test),
                ("gru", mouth),
                ("knn5", m.y_plane(codes[knn])),
                ("knn5_smoothed", m.y_plane(codes[knn_smoothed])),
            ]:
                estimate = (features_gap(y) - center) @ beta + gaps[:n].mean()
                gt = gaps[start:]
                report["lip_gap"][name] = {
                    "r": float(m.corr(estimate, gt)),
                    "mae_px": float((estimate - gt).abs().mean()),
                    "velocity_mae_px": float((estimate - gt).diff().abs().mean()),
                    "lag400ms_r": float(m.corr(estimate[:-10], gt[10:])),
                }
        dump(dst / "metrics.json", report)
        print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--out", type=Path, default=BASE / "outputs")
    args = p.parse_args()
    train(BASE / "dataset", args.out, args.steps)

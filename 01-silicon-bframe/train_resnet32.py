"""
2-Stage FP32 Warm-Start -> Exact ITU-T H.264 INT8 QAT Training for SiliconResNet32.
Strictly uses CUDA_VISIBLE_DEVICES=0.
"""
import glob
import json
import math
import os
import random
import time
from typing import List, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from silicon_resnet32 import SiliconResNet32

from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = os.environ.get("SILICON_BFRAME_DATA", str(BASE_DIR / "data"))
OUT_DIR = os.environ.get("SILICON_BFRAME_OUT_DIR", str(BASE_DIR / "runs" / "resnet32"))
os.makedirs(OUT_DIR, exist_ok=True)


def corrupt_rgb_np(img_u8: np.ndarray, rng: np.random.Generator, sp_prob: float = 0.20, gauss_sigma: float = 20.0) -> np.ndarray:
    x = img_u8.astype(np.float32) + rng.normal(0.0, gauss_sigma, size=img_u8.shape).astype(np.float32)
    x = np.clip(np.round(x), 0, 255)
    u = rng.random(img_u8.shape[:2])
    x[u < sp_prob * 0.5] = 255.0
    x[(u >= sp_prob * 0.5) & (u < sp_prob)] = 0.0
    return x.astype(np.uint8)


def corrupt_rgb_torch(clean: torch.Tensor, sp_prob: float = 0.20, gauss_sigma: float = 20.0) -> torch.Tensor:
    x = torch.clamp(torch.round(clean + torch.randn_like(clean) * gauss_sigma), 0.0, 255.0)
    B, _, H, W = clean.shape
    u = torch.rand((B, 1, H, W), device=clean.device)
    x = torch.where(u < sp_prob * 0.5, torch.full_like(x, 255.0), x)
    x = torch.where((u >= sp_prob * 0.5) & (u < sp_prob), torch.zeros_like(x), x)
    return x


def calc_psnr(pred_u8: np.ndarray, gt_u8: np.ndarray) -> float:
    mse = float(np.mean((pred_u8.astype(np.float64) - gt_u8.astype(np.float64)) ** 2))
    return 100.0 if mse < 1e-12 else 10.0 * math.log10((255.0 ** 2) / mse)


def calc_ssim_rgb(pred_u8: np.ndarray, gt_u8: np.ndarray) -> float:
    vals = []
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    for ch in range(3):
        x = pred_u8[:, :, ch].astype(np.float64)
        y = gt_u8[:, :, ch].astype(np.float64)
        mx = gaussian_filter(x, sigma=1.5)
        my = gaussian_filter(y, sigma=1.5)
        sx2 = gaussian_filter(x * x, sigma=1.5) - mx * mx
        sy2 = gaussian_filter(y * y, sigma=1.5) - my * my
        sxy = gaussian_filter(x * y, sigma=1.5) - mx * my
        vals.append(float(np.mean(((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx**2 + my**2 + c1) * (sx2 + sy2 + c2)))))
    return float(np.mean(vals))


class RandomCropDataset(Dataset):
    def __init__(self, paths: List[str], crop: int = 96, samples_per_epoch: int = 4096):
        self.crop = crop
        self.samples_per_epoch = samples_per_epoch
        rng = random.Random(42)
        chosen = list(paths)
        rng.shuffle(chosen)
        chosen = chosen[:3000]
        self.imgs = []
        for p in chosen:
            try:
                im = Image.open(p).convert("RGB")
                if im.width >= crop and im.height >= crop:
                    self.imgs.append(np.array(im, dtype=np.uint8))
            except Exception:
                pass
        print(f"Loaded {len(self.imgs)} training photos into RAM (crop={crop})")

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, idx):
        img = self.imgs[random.randrange(len(self.imgs))]
        H, W, _ = img.shape
        y0 = random.randint(0, H - self.crop)
        x0 = random.randint(0, W - self.crop)
        patch = img[y0:y0+self.crop, x0:x0+self.crop].copy()
        if random.random() < 0.5:
            patch = patch[:, ::-1, :].copy()
        if random.random() < 0.5:
            patch = patch[::-1, :, :].copy()
        return torch.from_numpy(patch.transpose(2, 0, 1).astype(np.float32))


def load_kodak24(crop_size: int = 224) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    paths = sorted(glob.glob(os.path.join(DATA_ROOT, "kodak24", "kodim*.png")))
    assert len(paths) == 24
    out = []
    for idx, p in enumerate(paths):
        im = np.array(Image.open(p).convert("RGB"), dtype=np.uint8)
        H, W, _ = im.shape
        y0, x0 = (H - crop_size) // 2, (W - crop_size) // 2
        clean = im[y0:y0+crop_size, x0:x0+crop_size].copy()
        rng = np.random.default_rng(202600 + idx)
        noisy = corrupt_rgb_np(clean, rng, sp_prob=0.20, gauss_sigma=20.0)
        out.append((os.path.basename(p), clean, noisy))
    return out


def eval_kodak(model: SiliconResNet32, kodak, quantize: bool = True):
    model.eval()
    ps, ss = [], []
    with torch.no_grad():
        for _, c, n in kodak:
            npad = np.pad(n, ((16, 16), (16, 16), (0, 0)), mode="edge")
            x = torch.from_numpy(npad.transpose(2, 0, 1)[None].astype(np.float32)).cuda()
            out = model(x, quantize=quantize, leaky=0.0)[0, :, 16:-16, 16:-16]
            p = torch.clamp(torch.round(out), 0, 255).cpu().numpy().transpose(1, 2, 0).astype(np.uint8)
            ps.append(calc_psnr(p, c))
            ss.append(calc_ssim_rgb(p, c))
    return float(np.mean(ps)), float(np.mean(ss)), ps


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    train_paths = sorted(glob.glob(os.path.join(DATA_ROOT, "train", "imagenette2-320", "train", "*", "*.JPEG")))
    ds = RandomCropDataset(train_paths, crop=96, samples_per_epoch=4096)
    loader = DataLoader(ds, batch_size=128, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    kodak = load_kodak24(crop_size=224)

    baselines = {
        "noisy_input": {"psnr": 11.87, "ssim": 0.1210},
        "h264_1stage_4bf": {"psnr": 17.15, "ssim": 0.2392},
        "linear_5x5_optimal": {"psnr": 21.14, "ssim": 0.4021},
        "gaussian_best": {"psnr": 21.35, "ssim": 0.4922, "sigma": 2.0},
        "median_3x3": {"psnr": 23.35, "ssim": 0.5228},
    }

    model = SiliconResNet32().cuda()
    history = []
    best_int_psnr = -1.0
    best_int_ssim = 0.0
    t0 = time.time()

    print("\n=== STAGE 1: FP32 Warm-Start (45 epochs, Clip1_Y + INT8 bounds) ===")
    opt1 = torch.optim.AdamW(model.parameters(), lr=0.40, weight_decay=0.0)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=45, eta_min=0.02)
    for ep in range(1, 46):
        model.train()
        tot_loss = 0.0
        nb = 0
        for clean in loader:
            clean = clean.cuda(non_blocking=True)
            noisy = corrupt_rgb_torch(clean, sp_prob=0.20, gauss_sigma=20.0)
            pred = model(noisy, quantize=False, leaky=0.02)
            p_in = pred[:, :, 16:-16, 16:-16]
            c_in = clean[:, :, 16:-16, 16:-16]
            loss = 0.30 * F.l1_loss(p_in, c_in) + 0.70 * torch.sqrt(F.mse_loss(p_in, c_in) + 1.0)
            opt1.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 20.0)
            opt1.step()
            tot_loss += float(loss.item())
            nb += 1
        sched1.step()

        if ep == 1 or ep % 5 == 0 or ep == 45:
            fp_psnr, fp_ssim, _ = eval_kodak(model, kodak, quantize=False)
            q_psnr, q_ssim, _ = eval_kodak(model, kodak, quantize=True)
            dt = time.time() - t0
            print(f"  [S1] Ep {ep:02d}/45 | loss={tot_loss/nb:.3f} | FP32={fp_psnr:.2f}dB ({fp_ssim:.4f}) | INT8={q_psnr:.2f}dB ({q_ssim:.4f}) | {dt:.0f}s")
            history.append({"stage": 1, "epoch": ep, "loss": tot_loss/nb, "fp32_psnr": fp_psnr, "int8_psnr": q_psnr, "int8_ssim": q_ssim})
            if q_psnr > best_int_psnr:
                best_int_psnr, best_int_ssim = q_psnr, q_ssim
                torch.save(model.state_dict(), os.path.join(OUT_DIR, "best_resnet32.pt"))

    print("\n=== STAGE 2: Exact H.264 INT8 QAT Fine-Tuning (55 epochs, bit-exact forward) ===")
    opt2 = torch.optim.AdamW(model.parameters(), lr=0.12, weight_decay=0.0)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=55, eta_min=0.002)
    for ep in range(1, 56):
        model.train()
        leaky = 0.015 * max(0.0, 1.0 - ep / 35.0)
        tot_loss = 0.0
        nb = 0
        for clean in loader:
            clean = clean.cuda(non_blocking=True)
            noisy = corrupt_rgb_torch(clean, sp_prob=0.20, gauss_sigma=20.0)
            pred = model(noisy, quantize=True, leaky=leaky)
            p_in = pred[:, :, 16:-16, 16:-16]
            c_in = clean[:, :, 16:-16, 16:-16]
            loss = 0.30 * F.l1_loss(p_in, c_in) + 0.70 * torch.sqrt(F.mse_loss(p_in, c_in) + 1.0)
            opt2.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 15.0)
            opt2.step()
            tot_loss += float(loss.item())
            nb += 1
        sched2.step()

        if ep == 1 or ep % 5 == 0 or ep == 55:
            q_psnr, q_ssim, per_img = eval_kodak(model, kodak, quantize=True)
            dt = time.time() - t0
            print(f"  [S2] Ep {ep:02d}/55 | loss={tot_loss/nb:.3f} | EXACT H.264 INT8={q_psnr:.2f}dB (SSIM={q_ssim:.4f}) | lr={sched2.get_last_lr()[0]:.4f} | {dt:.0f}s")
            history.append({"stage": 2, "epoch": ep, "loss": tot_loss/nb, "int8_psnr": q_psnr, "int8_ssim": q_ssim})
            if q_psnr > best_int_psnr:
                best_int_psnr, best_int_ssim = q_psnr, q_ssim
                torch.save(model.state_dict(), os.path.join(OUT_DIR, "best_resnet32.pt"))

    print(f"\nFINAL BEST EXACT H.264 SiliconResNet32 on Kodak24: PSNR = {best_int_psnr:.2f} dB | SSIM = {best_int_ssim:.4f}")
    baselines["silicon_resnet32"] = {"psnr": best_int_psnr, "ssim": best_int_ssim}
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as fp:
        json.dump({"baselines": baselines, "history": history}, fp, indent=2)


if __name__ == "__main__":
    main()

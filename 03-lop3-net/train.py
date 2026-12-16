"""
Final LOP3-NET & Equal-Accuracy FP16/INT8 MLP Training + SM86 Compilation Pipeline.
Strictly uses CUDA_VISIBLE_DEVICES=3 (visible as cuda:0).
MIT License.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

from lop3_net import (
    MultiBranchLOP3Net,
    compile_lop3_net,
    encode_thermometer,
    pack_bits_swar,
    unpack_pred_bits,
)


FASHION_CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]
MNIST_CLASSES = [str(i) for i in range(10)]


def load_dataset(name: str, data_root: str = "./data"):
    Path(data_root).mkdir(parents=True, exist_ok=True)
    if name == "fashion_mnist":
        tr = datasets.FashionMNIST(data_root, train=True, download=True)
        te = datasets.FashionMNIST(data_root, train=False, download=True)
        classes = FASHION_CLASSES
    elif name == "mnist":
        tr = datasets.MNIST(data_root, train=True, download=True)
        te = datasets.MNIST(data_root, train=False, download=True)
        classes = MNIST_CLASSES
    else:
        raise ValueError(f"Unknown dataset: {name}")

    x_tr = tr.data.to(torch.float32) / 255.0
    y_tr = tr.targets.to(torch.long)
    x_te = te.data.to(torch.float32) / 255.0
    y_te = te.targets.to(torch.long)
    return x_tr, y_tr, x_te, y_te, classes


@torch.no_grad()
def eval_lop3(model: MultiBranchLOP3Net, x_bin_g: torch.Tensor, y_g: torch.Tensor):
    model.eval()
    soft_ok = 0
    disc_ok = 0
    n = x_bin_g.shape[0]
    all_votes = []
    for i in range(0, n, 2048):
        xb = x_bin_g[i : i + 2048]
        yb = y_g[i : i + 2048]
        soft_ok += int((model(xb, tau=1.0, hard_ste=False).argmax(1) == yb).sum().item())
        votes = model.forward_discrete_votes(xb.to(torch.uint8))
        disc_ok += int((votes.argmax(1) == yb).sum().item())
        all_votes.append(votes.cpu().numpy())
    return soft_ok / n, disc_ok / n, np.concatenate(all_votes, axis=0)


def train_lop3(
    dataset_name: str,
    out_dir: Path,
    num_branches: int,
    k_in: int,
    width: int,
    depth: int,
    votes_per_class: int,
    thresholds: Tuple[float, ...],
    epochs: int,
    batch_size: int,
    lr: float,
    group_temp: float,
    direct_input: bool = False,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda")

    x_tr_img, y_tr, x_te_img, y_te, classes = load_dataset(dataset_name)
    x_tr_img_g = x_tr_img.to(device)
    y_tr_g = y_tr.to(device)
    x_te_bin_g = encode_thermometer(x_te_img.to(device), thresholds)
    y_te_g = y_te.to(device)
    in_dim = x_te_bin_g.shape[1]

    # Clean 55k / 5k train / val split (zero test-set peeking during training!)
    perm_split = torch.randperm(x_tr_img_g.shape[0], generator=torch.Generator().manual_seed(seed))
    val_idx = perm_split[:5000].to(device)
    tr_idx = perm_split[5000:].to(device)

    x_fit_img_g = x_tr_img_g[tr_idx]
    y_fit_g = y_tr_g[tr_idx]
    x_fit_bin_g = encode_thermometer(x_fit_img_g, thresholds)
    x_val_bin_g = encode_thermometer(x_tr_img_g[val_idx], thresholds)
    y_val_g = y_tr_g[val_idx]

    # Filter out dead always-zero border pixels (computed strictly on train split)
    stds = x_fit_bin_g.std(dim=0).cpu().numpy()
    active_ids = np.nonzero(stds > 0.05)[0]
    print(
        f"[{dataset_name}] in_dim={in_dim}, active_bits={len(active_ids)}/{in_dim}, "
        f"thresholds={thresholds}, config={num_branches}br x (k={k_in}, w={width}, d={depth}, v={votes_per_class}, direct={direct_input})"
    )

    model = MultiBranchLOP3Net(
        in_dim=in_dim,
        num_classes=10,
        num_branches=num_branches,
        k_in=k_in,
        width=width,
        depth=depth,
        votes_per_class=votes_per_class,
        direct_input=direct_input,
        active_ids=active_ids,
        thresholds=thresholds,
        group_temp=group_temp,
        seed=seed,
        init_std=0.25,
        residual_bias=0.0,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.08)

    use_hflip = False  # Fixed-wire logic gates are not mirror-invariant
    # Precompute horizontally flipped binary features for Fashion-MNIST so zero runtime overhead!
    x_fit_bin_flip_g = encode_thermometer(torch.flip(x_fit_img_g, dims=[2]), thresholds) if use_hflip else None

    t0 = time.perf_counter()
    best_val_disc = -1.0
    best_state = None
    history = []
    n_fit = x_fit_bin_g.shape[0]

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_fit, device=device)
        total_loss = 0.0
        steps = 0
        for i in range(0, n_fit, batch_size):
            idx = perm[i : i + batch_size]
            if use_hflip:
                fl = (torch.rand(idx.shape[0], 1, device=device) < 0.5)
                xb = torch.where(fl, x_fit_bin_flip_g[idx], x_fit_bin_g[idx])
            else:
                xb = x_fit_bin_g[idx]
            yb = y_fit_g[idx]

            logits = model(xb, tau=1.0, hard_ste=False)
            loss = F.cross_entropy(logits, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1
        scheduler.step()

        if ep % 20 == 0 or ep == epochs or ep == 1:
            val_soft, val_disc, _ = eval_lop3(model, x_val_bin_g, y_val_g)
            dt = time.perf_counter() - t0
            print(
                f"[{dataset_name}] Ep {ep:3d}/{epochs} ({dt:5.1f}s) | lr={scheduler.get_last_lr()[0]:.4f} "
                f"| loss={total_loss/steps:.4f} | val_soft={val_soft*100:.2f}% val_disc={val_disc*100:.2f}% "
                f"gap={(val_soft-val_disc)*100:+.2f}%"
            )
            history.append(
                {
                    "epoch": ep,
                    "loss": round(total_loss / steps, 5),
                    "val_soft": round(val_soft, 5),
                    "val_disc": round(val_disc, 5),
                }
            )
            if val_disc >= best_val_disc:
                best_val_disc = val_disc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    test_soft, test_disc, votes_pt = eval_lop3(model, x_te_bin_g, y_te_g)
    gap = test_soft - test_disc
    print(
        f"\n>>> [{dataset_name}] FINAL LOP3-NET TEST: soft={test_soft*100:.2f}% | "
        f"discrete={test_disc*100:.2f}% | gap={gap*100:+.2f}%"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "config": {
                "dataset": dataset_name,
                "in_dim": in_dim,
                "num_classes": 10,
                "num_branches": num_branches,
                "k_in": k_in,
                "width": width,
                "depth": depth,
                "votes_per_class": votes_per_class,
                "direct_input": direct_input,
                "thresholds": list(thresholds),
                "group_temp": group_temp,
                "total_gates": model.total_gates(),
            },
        },
        out_dir / "lop3_model.pt",
    )

    # Compile to SM86 LOP3.LUT & verify 100.000% bit-exactness on ALL 10,000 test images!
    compiled = compile_lop3_net(model, out_dir / "compiled", kernel_prefix=f"lop3_{dataset_name}")
    x_te_bin_np = x_te_bin_g.cpu().numpy().astype(np.uint8)
    x_packed, _ = pack_bits_swar(x_te_bin_np)
    votes_gpu, pred_bits_gpu = compiled.run_votes_np(x_packed, num_samples=len(y_te))
    pred_gpu = unpack_pred_bits(pred_bits_gpu, n_samples=len(y_te))
    pred_pt = votes_pt.argmax(axis=1).astype(np.uint8)

    vote_exact = int((votes_gpu == votes_pt).sum())
    pred_exact = int((pred_gpu == pred_pt).sum())
    gpu_acc = float((pred_gpu == y_te.numpy()).mean())

    s = compiled.stats_fast
    print(f"=== COMPILED SM86 LOP3-NET ({dataset_name}) ===")
    print(f"Total SASS insts : {s.total_instructions} ({s.code_bytes/1024:.1f} KiB / 128.0 KiB L1 I-Cache -> fits={s.fits_l1_icache})")
    print(f"LOP3.LUT count   : {s.lop3_count} ({100.0*s.lop3_count/s.total_instructions:.1f}%)")
    print(f"Weight LDG       : {s.weight_ldg_count} | Input LDG: {s.ldg_count} | STL/LDL spills: {s.stl_count}/{s.ldl_count}")
    print(f"Registers/thread : {s.registers_per_thread} | Weight VRAM: 0 bytes | User cmem/gmem: {s.cmem_user_bytes}B/{s.gmem_bytes}B")
    print(f"Bit-exact votes  : {vote_exact}/{votes_pt.size} ({100.0*vote_exact/votes_pt.size:.4f}%)")
    print(f"Bit-exact preds  : {pred_exact}/{len(y_te)} ({100.0*pred_exact/len(y_te):.4f}%)")
    print(f"GPU Test Acc     : {gpu_acc*100:.2f}%")
    assert vote_exact == votes_pt.size
    assert pred_exact == len(y_te)

    np.savez_compressed(
        out_dir / "lop3_test_outputs.npz",
        votes=votes_gpu,
        pred=pred_gpu,
        targets=y_te.numpy().astype(np.uint8),
        images=(x_te_img.numpy() * 255).astype(np.uint8),
    )

    summary = {
        "dataset": dataset_name,
        "classes": classes,
        "thresholds": list(thresholds),
        "in_dim": in_dim,
        "total_neural_gates": model.total_gates(),
        "test_soft_acc": test_soft,
        "test_discrete_acc": test_disc,
        "test_gpu_acc": gpu_acc,
        "discretization_gap": gap,
        "bit_exact_votes": f"{vote_exact}/{votes_pt.size}",
        "bit_exact_preds": f"{pred_exact}/{len(y_te)}",
        "train_seconds": round(time.perf_counter() - t0, 2),
        "sass_fast": asdict(s),
        "sass_u8": asdict(compiled.stats_u8),
        "history": history,
    }
    (out_dir / "lop3_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


class BaselineMLP(nn.Module):
    def __init__(self, hidden: Tuple[int, ...], num_classes: int = 10):
        super().__init__()
        dims = [784] + list(hidden) + [num_classes]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.reshape(x.shape[0], -1))


def train_mlp_baselines(dataset_name: str, out_dir: Path, epochs: int = 35, seed: int = 42):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    x_tr_img, y_tr, x_te_img, y_te, _ = load_dataset(dataset_name)
    x_tr_g = x_tr_img.to(device)
    y_tr_g = y_tr.to(device)
    x_te_g = x_te_img.to(device)
    y_te_g = y_te.to(device)
    use_hflip = dataset_name == "fashion_mnist"

    configs = {
        "mlp_match": (64, 32),
        "mlp_tiny": (128, 64),
        "mlp_small": (256, 128),
        "mlp_medium": (512, 256),
        "mlp_large": (1024, 512),
    }
    results = {}
    for name, hidden in configs.items():
        model = BaselineMLP(hidden).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(x_tr_g.shape[0], device=device)
            for i in range(0, x_tr_g.shape[0], 256):
                idx = perm[i : i + 256]
                xb = x_tr_g[idx]
                if use_hflip:
                    fl = (torch.rand(xb.shape[0], 1, 1, device=device) < 0.5)
                    xb = torch.where(fl, torch.flip(xb, dims=[2]), xb)
                loss = F.cross_entropy(model(xb), y_tr_g[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            acc_fp32 = float((model(x_te_g).argmax(1) == y_te_g).float().mean().item())
            model_fp16 = model.half()
            pred_fp16 = model_fp16(x_te_g.half()).argmax(1)
            acc_fp16 = float((pred_fp16 == y_te_g).float().mean().item())
        n_params = sum(p.numel() for p in model.parameters())
        fp16_bytes = n_params * 2
        int8_bytes = n_params * 1
        print(
            f"[{dataset_name}] {name:10s} {str(hidden):10s}: params={n_params:9,d} | "
            f"FP16={fp16_bytes/1024:7.1f} KiB | acc_fp16={acc_fp16*100:.2f}%"
        )
        torch.save({"state_dict": model.float().cpu().state_dict(), "hidden": hidden}, out_dir / f"{name}.pt")
        np.save(out_dir / f"{name}_preds.npy", pred_fp16.cpu().numpy().astype(np.uint8))
        results[name] = {
            "hidden": list(hidden),
            "params": n_params,
            "fp16_weight_bytes": fp16_bytes,
            "int8_weight_bytes": int8_bytes,
            "acc_fp32": acc_fp32,
            "acc_fp16": acc_fp16,
        }
    (out_dir / "mlp_baselines.json").write_text(json.dumps(results, indent=2))
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["fashion_mnist", "mnist"], required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--branches", type=int, default=16)
    p.add_argument("--k-in", type=int, default=60)
    p.add_argument("--width", type=int, default=60)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--votes", type=int, default=6)
    p.add_argument("--thresholds", type=str, default="0.12,0.55")
    p.add_argument("--epochs", type=int, default=180)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=0.025)
    p.add_argument("--group-temp", type=float, default=7.0)
    p.add_argument("--direct-input", action="store_true")
    p.add_argument("--skip-mlp", action="store_true")
    args = p.parse_args()

    th = tuple(float(x) for x in args.thresholds.split(","))
    out_dir = Path(args.out_dir)
    train_lop3(
        dataset_name=args.dataset,
        out_dir=out_dir,
        num_branches=args.branches,
        k_in=args.k_in,
        width=args.width,
        depth=args.depth,
        votes_per_class=args.votes,
        thresholds=th,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        group_temp=args.group_temp,
        direct_input=args.direct_input,
    )
    if not args.skip_mlp:
        train_mlp_baselines(args.dataset, out_dir)


if __name__ == "__main__":
    main()

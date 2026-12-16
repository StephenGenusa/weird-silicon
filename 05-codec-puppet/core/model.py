"""Audio to coherent H.264 prediction fields and straight-through atlas training."""

import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from avc import commands, picture

H, W = 48, 96
LOOK = 2
K = 14


def layout():
    # First ten contiguous 6x3 fields, then four fields split across free slots.
    grid = np.arange(256).reshape(16, 16)
    full = [grid[y : y + 3, x : x + 6].flatten() for y in range(0, 15, 3) for x in (0, 6)]
    rest = np.r_[grid[:15, 12:].flatten(), grid[-1]].reshape(-1)
    return np.vstack(full + [rest[:72].reshape(4, 18)])


def y_plane(b):
    return b[..., :256].reshape(-1, 3, 6, 16, 16).transpose(2, 3).reshape(-1, H, W)


def pack(y):
    return y.reshape(-1, 3, 16, 6, 16).transpose(2, 3).reshape(-1, 18, 256)


def window(mel, look=LOOK):
    """4 mel slices per video frame, plus optional future context."""
    return (
        torch.cat((mel, mel[-1:].expand(look, -1, -1)), 0)
        .unfold(0, look + 1, 1)
        .permute(0, 3, 1, 2)
        .flatten(1)
    )


class Audio(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Sequential(
            nn.Linear(320 * (LOOK + 1), 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.25)
        )
        self.gru = nn.GRU(128, 128, batch_first=True)
        self.output = nn.Sequential(nn.Dropout(0.15), nn.Linear(128, K))

    def forward(self, x, state=None):
        h, state = self.gru(self.input(x), state)
        return self.output(h), state


def ssim(a, b, win=8):
    def pool(x):
        return F.avg_pool2d(x.unsqueeze(1), win, win // 2)

    a1, b1, aa, bb, ab = pool(torch.cat([a, b, a * a, b * b, a * b])).chunk(5)
    return (
        (2 * a1 * b1 + 0.01**2)
        * (2 * (ab - a1 * b1) + 0.03**2)
        / ((a1 * a1 + b1 * b1 + 0.01**2) * (aa + bb - a1 * a1 - b1 * b1 + 0.03**2))
    ).mean((1, 2, 3))


def seam_loss(y, truth, background):
    """Match internal edge differences and join outer edges to portrait."""
    loss = 0.0
    for a, b, c in ((y, truth, background), (y.mT, truth.mT, background.mT)):
        loss = loss + (a.diff(dim=-1)[..., 15::16] - b.diff(dim=-1)[..., 15::16]).abs().mean()
        loss = loss + (a[..., [0, -1]] - c[..., [0, -1]]).abs().mean()
    return loss


class Simulator(nn.Module):
    def __init__(self, init, mb, bg, blend=None):
        super().__init__()
        self.atlas = nn.Parameter(init.clone())
        self.register_buffer("fields", torch.as_tensor(layout(), device=init.device))
        # All varying bits per code are exact signed Golombs of predicted MVD.
        # Count whole escaped NALs for the same POC including skip runs and padding.
        bits = [8 * len(picture(0, commands(mb, ids)[0])) for ids in layout()]
        self.register_buffer("rate", init.new_tensor(bits))
        self.register_buffer("bg", y_plane(bg))
        self.register_buffer("origin", init.clone())
        ramp = torch.ones_like(init)
        if blend is not None:
            ramp[layout().flatten()] = blend.repeat(K, 1, 1).flatten(0, 1)
        self.register_buffer("ramp", ramp)

    def quantized(self):
        x = self.origin + self.ramp * (self.atlas.clamp(0, 1) - self.origin)
        return x + ((x * 255).round() / 255 - x).detach()

    def forward(self, prob):
        weights = prob + (F.one_hot(prob.argmax(-1), K).float() - prob).detach()
        # One logit per legal, correlated field of 18 tile addresses.
        return (weights @ self.quantized()[self.fields].flatten(1)).reshape(-1, 18, 384)


def cluster(blocks, mb, bg, mask):
    """Weighted k-means, snapped to sharp medoids. Only fit on training data."""
    y = y_plane(blocks)
    x = F.avg_pool2d((y * mask).unsqueeze(1), 2).flatten(1)
    x = x - x.mean(0)
    best = float("inf")
    for _ in range(5):
        centers = x[torch.randperm(len(x))[:K]]
        for it in range(25):
            d = torch.cdist(x, centers).square()
            labels = d.argmin(1)
            assign = F.one_hot(labels, K).float()
            centers = (assign.T @ x) / assign.sum(0).clamp_min(1)[:, None]
        score = d.min(1).values.mean().item()
        if score < best:
            best = score
            med = d.argmin(0)
            dist = d
    # Composite once, independently of inference. Smooth boundary to static portrait.
    iy, ix = torch.meshgrid(
        torch.arange(H, device=x.device), torch.arange(W, device=x.device), indexing="ij"
    )
    alpha = (
        (torch.minimum(torch.minimum(iy, H - 1 - iy), torch.minimum(ix, W - 1 - ix)) / 7)
        .clamp(0, 1)
        .float()
    )
    # Keep the outer cheek and chin from the reference. The soft window
    # applies to the learned updates as well as the medoid initialization.
    alpha = alpha * ((mask - 0.06) / 0.26).clamp(0, 1)
    l = pack(alpha)
    c = F.avg_pool2d(l.view(-1, 16, 16), 2).view(1, 18, 64)
    blend = torch.cat((l, c, c), -1)
    init = bg.new_full((256, 384), 128 / 255)
    init[layout().flatten()] = (bg + (blocks[med] - bg) * blend).flatten(0, 1)
    return Simulator(init, mb, bg, blend), dist.argmin(1), dist


def corr(x, y):
    a = x - x.mean()
    b = y - y.mean()
    return (a * b).sum() / ((a.square().sum() * b.square().sum()).sqrt().clamp_min(1e-8))


def smooth(logits, strength, similarity=None):
    """Causal exponential smoothing in probability space."""
    p = logits.softmax(-1)
    if strength:
        # Truncated EMA over current and previous three.
        p = F.pad(p.T[None], (3, 0), mode="replicate")[0].T.unfold(0, 4, 1)
        p = p @ p.new_tensor(
            [strength**3, strength**2 * (1 - strength), strength * (1 - strength), 1 - strength]
        )
    if similarity is not None:
        p = p @ similarity
    return p.argmax(-1)


def fit(mel, blocks, mb, bg, mask, n, valid, steps=500):
    model = Audio().cuda()
    sim, labels, d = cluster(blocks[:n], mb, bg, mask)
    # Auxiliary visual distribution gives nearby visemes partial credit.
    soft = (-d / (d.min(-1).values.mean().clamp_min(1e-5) * 0.35)).softmax(1)
    weights = 0.65 * F.one_hot(labels, K).float() + 0.35 * soft
    targets = blocks[:n]
    opt = torch.optim.AdamW(
        [
            {"params": model.parameters(), "lr": 0.002},
            {"params": [sim.atlas], "lr": 0.00065, "weight_decay": 0},
        ],
        weight_decay=0.015,
    )
    X = window(mel[:n])
    vx = window(mel[n:valid])
    vy = y_plane(blocks[n:valid])
    trainy = y_plane(targets)
    # First component of train-only centered, weighted mouth variation as a
    # continuous articulation proxy. Fix sign by alignment with darkness.
    mean = trainy.mean(0)
    z = ((trainy - mean) * mask).flatten(1)
    axis = torch.randn_like(z[0])
    for _ in range(25):
        axis = F.normalize(z.T @ (z @ axis), dim=0)
    axis = axis.reshape(H, W) * mask
    axis *= 1 if axis.sum() < 0 else -1
    scale = (trainy * axis).sum((1, 2)).std().clamp_min(0.01)
    axis = axis / scale
    val_motion = (vy * axis).sum((1, 2))
    clip = min(32, n)
    best = -1e9
    for step in range(steps):
        model.train()
        idx = torch.randint(n - clip + 1, (6, 1), device="cuda") + torch.arange(clip, device="cuda")
        x = X[idx]
        x = x + torch.randn_like(x) * 0.1 + torch.randn_like(x[:, :1]) * 0.12
        logits, _ = model(x)
        prob = logits.flatten(0, 1).softmax(-1)
        flat = idx.flatten()
        target = targets[flat]
        out = sim(prob)
        y = y_plane(out)
        truth = y_plane(target)
        ce = -(weights[flat] * logits.flatten(0, 1).log_softmax(-1)).sum(1).mean()
        lum = ((y - truth).abs() * (0.4 + mask)).mean()
        vis = (
            lum
            + 0.10 * (1 - ssim(y, truth).mean())
            + 0.4 * (out[..., 256:] - target[..., 256:]).abs().mean()
        )
        seam = seam_loss(y, truth, sim.bg)
        motion = ((y - truth) * axis).sum((1, 2)).view(-1, clip)
        temp = motion.diff(dim=1).abs().mean()
        temp = temp + 0.3 * (y * axis).sum((1, 2)).reshape(-1, clip).diff(dim=1).abs().mean()
        rate = (prob @ sim.rate).mean() / 256
        # Anchor the learned dictionary against averaging its more extreme poses away.
        oracle = sim.quantized()[sim.fields[labels[flat]]]
        anchor = (oracle - target).abs().mean()
        loss = (
            ce
            + 4 * vis
            + 0.8 * seam
            + 0.16 * motion.abs().mean()
            + 0.075 * temp
            + 0.025 * rate
            + 6 * anchor
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if (step + 1) % 20 == 0 or step + 1 == steps:
            with torch.no_grad():
                model.eval()
                v = model(vx[None])[0][0]
                poses = y_plane(sim.quantized()[sim.fields])
                distances = torch.cdist((poses * mask).flatten(1), (poses * mask).flatten(1))
                affinity = torch.exp(-distances / distances.mean().clamp_min(1e-5))
                # Smoothed posterior decoding stays on the discrete set of legal
                # fields while reducing jumps between nearly equivalent classes.
                for strength, similarity in [
                    (a, b) for a in (0.0, 0.38, 0.58) for b in (None, affinity)
                ]:
                    ids = smooth(v, strength, similarity)
                    pred = y_plane(sim.quantized()[sim.fields[ids]])
                    motion = (pred * axis).sum((1, 2))
                    score = (
                        corr(motion, val_motion)
                        - 0.22 * (motion - val_motion).diff().abs().mean()
                        - 0.15 * (motion - val_motion).abs().mean()
                        + ssim(pred, vy).mean()
                    ).item()
                    if score > best:
                        best = score
                        saved = (
                            copy.deepcopy(model.state_dict()),
                            sim.quantized().detach().clone(),
                            strength,
                            step + 1,
                            similarity,
                        )
                if (step + 1) % 100 == 0:
                    print(
                        "step",
                        step + 1,
                        "loss",
                        round(loss.item(), 4),
                        "best val",
                        round(best, 4),
                        saved[2:4],
                        flush=True,
                    )
    state, atlas, strength, epoch, similarity = saved
    model.load_state_dict(state)
    return model.eval(), atlas, axis, labels, strength, epoch, similarity

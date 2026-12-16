"""CPU-only generation from a frozen checkpoint and normalized-format log-Mel.
No input video or decoded pixel buffer is needed at generation time.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from model import Audio, layout, smooth, window
from mux import mux
from render import audio_slice, emit


@torch.inference_mode()
def replay(checkpoint, mel, audio, start, dst):
    torch.set_num_threads(1)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Audio().eval()
    model.load_state_dict(ck["net"])
    x = np.load(mel)
    if x.shape[0] == 80:
        x = x.T
    assert x.shape[1] == 80 and len(x) % 4 == 0 and 0 <= start < len(x) // 4
    x = torch.as_tensor(x, dtype=torch.float).reshape(-1, 4, 80)[start:]
    data = window((x - ck["mu"]) / ck["std"])
    scores = model(data[None])[0][0]
    preds = smooth(scores, ck["strength"], ck["similarity"]).tolist()
    dst.mkdir(parents=True, exist_ok=True)
    emit(dst, ck["mb"].numpy(), layout(), ck["atlas"].numpy(), ck["portrait"].numpy(), preds, start)
    audio_slice(audio, dst / "holdout.wav", start, len(preds))
    mux(dst / "puppet_demo.h264", dst / "holdout.wav", dst / "puppet_demo_with_audio.mp4")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ["checkpoint", "mel", "audio", "dst"]:
        p.add_argument(arg, type=Path)
    p.add_argument("--start", type=int, default=0)
    args = p.parse_args()
    replay(args.checkpoint, args.mel, args.audio, args.start, args.dst)

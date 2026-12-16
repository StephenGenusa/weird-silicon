"""Ephemeral synthetic geometry to exercise the entire pipeline, including mux."""

import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from render import dump
from run import BASE, train

with TemporaryDirectory(dir=BASE / "outputs") as tmp:
    ds = Path(tmp)
    N = 500
    dump(
        ds / "MANIFEST.json",
        {
            "dataset_name": "synthetic",
            "num_frames": N,
            "fps": 25,
            "width": 256,
            "height": 256,
            "splits_summary": {"val_range": [400, N]},
        },
    )
    dump(ds / "mouth_bbox.json", {"x": 80, "y": 144, "w": 96, "h": 48})
    raw = np.full((N, 384, 256), 128, dtype=np.uint8)
    signal = np.sin(np.arange(N) * 0.33)
    y, x = np.ogrid[:256, :256]
    for i, v in enumerate(signal):
        raw[i, :256][((x - 128) / 24) ** 2 + ((y - 168) / (9 + v * 6)) ** 2 < 1] = 30
    np.save(ds / "lip_gap.npy", signal)
    raw.tofile(ds / "frames_yuv420p.raw")
    with wave.open(str(ds / "audio_16k.wav"), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "none"))
        f.writeframes((np.sin(np.arange(N * 640) * 0.3) * 2000).astype("<i2").tobytes())
    np.save(
        ds / "mel_100hz.npy",
        (
            signal.repeat(4)[:, None] + np.random.default_rng(0).normal(size=(4 * N, 80)) * 0.1
        ).astype("f"),
    )
    metrics = train(ds, ds / "artifacts", 80, synthetic=True)
    assert metrics["gru"]["articulation_corr"] > 0.8
    from replay import replay

    replay(ds / "artifacts/puppet.pt", ds / "mel_100hz.npy", ds / "audio_16k.wav", 400, ds / "cpu")
    assert (ds / "cpu/puppet_demo.h264").read_bytes() == (
        ds / "artifacts/puppet_demo.h264"
    ).read_bytes()

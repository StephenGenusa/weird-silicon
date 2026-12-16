"""Fixed 256x256 Annex B, H.264 Baseline, 25 fps. No encoder dependency."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "reference"))
from avc_atlas import PPS, end, iframe, nal, se, u, ue

# Level 3, 2 reference frames, 16-bit type-0 POC, progressive, VUI 50/2.
SPS = nal(
    0x67,
    end(
        u(66, 8)
        + u(0, 8)
        + u(30, 8)
        + ue(0) * 3
        + ue(12)
        + ue(2)
        + "0"
        + ue(15) * 2
        + "1101"
        + "00001"
        + u(1, 32)
        + u(50, 32)
        + "10000"
    ),
)
FRAME = 256 * 384


def blockify(frames):
    """Planar I420 bytes [N,98304] to [N,256,384]."""
    a = np.asarray(frames).reshape(-1, FRAME)
    return np.concatenate(
        [
            a[:, i:j].reshape(-1, 16, d, 16, d).transpose(0, 1, 3, 2, 4).reshape(len(a), 256, d * d)
            for i, j, d in [(0, 65536, 16), (65536, 81920, 8), (81920, FRAME, 8)]
        ],
        2,
    )


def planes(blocks, rows=16, cols=16):
    return [
        blocks[..., i:j]
        .reshape(-1, rows, cols, d, d)
        .transpose(0, 1, 3, 2, 4)
        .reshape(-1, rows * d, cols * d)
        for i, j, d in [(0, 256, 16), (256, 320, 8), (320, 384, 8)]
    ]


def raw(blocks):
    return np.concatenate([p.reshape(len(p), -1) for p in planes(blocks)], 1)


def startup(atlas, neutral):
    assert all(b.shape == (256, 384) and b.dtype == np.uint8 for b in (atlas, neutral))
    return (
        SPS + PPS + iframe(True, list(map(bytes, atlas))) + iframe(False, list(map(bytes, neutral)))
    )


def header(index):
    assert 0 <= index < 32766
    return ue(0) * 3 + u(2, 4) + u((index + 2) * 2, 16) + "00" + se(0) + ue(1)


def predictor(a, b, c):
    same = [v for v in (a, b, c) if v is not None]
    if len(same) == 1:
        return same[0]
    x, y, z = a or (0, 0), b or (0, 0), c or (0, 0)
    return tuple(sorted(triple)[1] for triple in zip(x, y, z))


def commands(indices, tiles):
    """Precompute MB syntax for a field. Interior rectangle ensures all exterior
    P_Skip have a zero A or B neighbor. ref_idx_l0=1 uses te(v)=0."""
    indices = list(map(int, indices))
    assert len(indices) == len(tiles)
    xx, yy = [j % 16 for j in indices], [j // 16 for j in indices]
    assert 0 < min(xx) <= max(xx) < 15 and 0 < min(yy) <= max(yy) < 15
    assert indices == [
        y * 16 + x for y in range(min(yy), max(yy) + 1) for x in range(min(xx), max(xx) + 1)
    ]
    s = ""
    prev = -1
    mv = {}
    for j, t in zip(indices, map(int, tiles)):
        assert 0 <= t < 256
        dx, dy = 64 * (t % 16 - j % 16), 64 * (t // 16 - j // 16)
        px, py = predictor(mv.get(j - 1), mv.get(j - 16), mv.get(j - 15))
        s += ue(j - prev - 1) + ue(0) + "0" + se(dx - px) + se(dy - py) + ue(0)
        mv[j] = (dx, dy)
        prev = j
    return s + ue(255 - prev), list(mv.values())


def picture(index, syntax):
    return nal(1, end(header(index) + syntax))


def verify_p(data, index, indices, tiles):
    """Parse emitted RBSP including skip runs, refs, MVD, CBP and trailing bits."""
    assert data[:5] == b"\x00\x00\x00\x01\x01"
    b = "".join(u(x, 8) for x in data[5:].replace(b"\0\0\3", b"\0\0"))
    pos = 0

    def read(n):
        nonlocal pos
        pos += n
        return int(b[pos - n : pos], 2)

    def golomb():
        n = b.index("1", pos) - pos
        return read(2 * n + 1) - 1

    def signed():
        v = golomb()
        return (v + 1) // 2 if v % 2 else -v // 2

    assert [golomb() for _ in range(3)] == [0] * 3 and read(4) == 2
    assert read(16) == (index + 2) * 2 and read(2) == 0 and signed() == 0 and golomb() == 1
    j = 0
    field = {}
    actual = []
    while j < 256:
        j += golomb()
        if j >= 256:
            break
        assert golomb() == 0 and read(1) == 0
        a, bv, c = [field.get(j + d) for d in (-1, -16, -15)]
        nb = [v for v in (a, bv, c) if v is not None]
        pred = (
            nb[0] if len(nb) == 1 else np.median(nb + [(0, 0)] * (3 - len(nb)), axis=0).astype(int)
        )
        x, y = int(pred[0]) + signed(), int(pred[1]) + signed()
        field[j] = x, y
        assert (x % 64, y % 64) == (0, 0) and golomb() == 0  # inter coded_block_pattern=0
        actual.append((j % 16 + x // 64, j // 16 + y // 64))
        j += 1
    assert (
        j == 256 and list(field) == list(indices) and actual == [(t % 16, t // 16) for t in tiles]
    )
    assert b[pos:] == "1" + "0" * ((-pos - 1) % 8)
    return len(field)

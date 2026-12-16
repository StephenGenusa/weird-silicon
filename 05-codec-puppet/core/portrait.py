"""Static reference preparation for GRID's lower replicated border."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

import avc


def soften_padding(raw):
    """Use the last real shirt rows instead of repeating a single scanline.

    The stabilized GRID portrait has constant-column padding from about
    row 220 down. Remap only rows below the chin once, with soft focus and
    a mild lower vignette. Nothing changes above y=192 or during playback.
    """
    planes = avc.planes(avc.blockify(raw))
    output = []
    for index, plane in enumerate(planes):
        d = 1 if index == 0 else 2
        src = plane[0].astype(np.float32)
        y, x = np.indices(src.shape, dtype=float) * d
        k = ((y - 192) / 63).clip(0, 1)
        u = x - 128
        sy = y - 38 * k**1.5
        sx = (
            128 + u * (1 - 0.12 * k**1.6) + np.tanh(u / 10) * np.exp(-((u / 52) ** 2)) * k**1.6 * 25
        )
        a = map_coordinates(src, [sy / d, sx / d], order=1, mode="nearest")
        a = (1 - k) * a + k * gaussian_filter(a, 2 / d)
        if index == 0:
            a = 16 + (a - 16) * (1 - 0.22 * k**2)
        output.append(a.round().astype(np.uint8).ravel())
    return avc.blockify(np.concatenate(output))[0]

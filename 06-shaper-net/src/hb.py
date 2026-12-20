# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Thin HarfBuzz wrappers: in-process (uharfbuzz) and the stock hb-shape CLI."""
import subprocess

import uharfbuzz as uhb


class Shaper:
    def __init__(self, font_path):
        with open(font_path, "rb") as f:
            self.blob = uhb.Blob(f.read())
        self.face = uhb.Face(self.blob)
        self.font = uhb.Font(self.face)

    def shape(self, text, features=None):
        buf = uhb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        uhb.shape(self.font, buf, features or {})
        return [self.font.glyph_to_string(i.codepoint) for i in buf.glyph_infos]


def hb_shape_cli(font_path, texts, hb_shape="hb-shape"):
    """Shape many single-line texts with the hb-shape binary; returns glyph-name lists."""
    assert all("\n" not in t for t in texts)
    out = subprocess.run(
        [hb_shape, font_path, "--no-positions", "--no-clusters", "--no-advances"],
        input=("\n".join(texts) + "\n").encode("utf-8"), capture_output=True, check=True).stdout.decode("utf-8")
    lines = out.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    assert len(lines) == len(texts), (len(lines), len(texts))
    res = []
    for l in lines:
        assert l.startswith("[") and l.endswith("]"), l[:80]
        res.append(l[1:-1].split("|") if len(l) > 2 else [])
    return res

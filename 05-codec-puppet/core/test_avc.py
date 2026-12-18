import subprocess
import unittest
from pathlib import Path

import numpy as np

import avc
import avc_atlas


def decode(stream):
    r = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "warning",
            "-xerror",
            "-threads",
            "2",
            "-f",
            "h264",
            "-i",
            "pipe:0",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        input=stream,
        check=False,
        capture_output=True,
    )
    assert not r.returncode and not r.stderr, r.stderr
    return np.frombuffer(r.stdout, np.uint8).reshape(-1, avc.FRAME)


class TestAVC(unittest.TestCase):
    def test_codec(self):
        rng = np.random.default_rng(402)
        refs = rng.integers(0, 256, size=(2, avc.FRAME), dtype=np.uint8)
        refs[0, :5000] = 0
        atlas, bg = avc.blockify(refs)
        np.testing.assert_array_equal(refs, avc.raw(np.stack((atlas, bg))))
        stream = bytearray(avc.startup(atlas, bg))
        expected = list(refs)
        for i in range(100):
            m = np.arange(256).reshape(16, 16)[8:11, 5:11].flatten()
            ids = rng.integers(0, 256, len(m)) if i else m
            s, _ = avc.commands(m, ids)
            p = avc.picture(i, s)
            self.assertEqual(avc.verify_p(p, i, m, ids), 18)
            stream += p
            frame = bg.copy()
            frame[m] = atlas[ids]
            expected.append(avc.raw(frame)[0])
        np.testing.assert_array_equal(decode(stream), np.stack(expected))
        with self.assertRaises(AssertionError):
            avc.verify_p(p[:-1] + b"\0", 99, m, ids)

    def test_unsafe_shape(self):
        with self.assertRaises(AssertionError):
            avc.commands([23, 25], [0, 1])

    def test_atlas_primitives_and_emulation_prevention(self):
        self.assertEqual(avc_atlas.u(0, 4), "0000")
        self.assertEqual(avc_atlas.u(5, 4), "0101")
        self.assertEqual([avc_atlas.ue(i) for i in range(5)], ["1", "010", "011", "00100", "00101"])
        self.assertEqual([avc_atlas.se(i) for i in (0, 1, -1, 2, -2)], ["1", "010", "011", "00100", "00101"])
        # Byte-aligned vs unaligned RBSP trailing bits
        self.assertEqual(avc_atlas.end(""), b"\x80")
        self.assertEqual(avc_atlas.end("0101010"), b"\x55")
        self.assertEqual(avc_atlas.end("01010101"), b"\x55\x80")
        # Emulation prevention bytes for 00 00 {00,01,02,03} and non-trigger 00 00 04
        for trigger in (0, 1, 2, 3):
            self.assertEqual(
                avc_atlas.nal(0x65, bytes([0, 0, trigger])),
                bytes([0, 0, 0, 1, 0x65, 0, 0, 3, trigger]),
            )
        self.assertEqual(
            avc_atlas.nal(0x65, bytes([0, 0, 4])),
            bytes([0, 0, 0, 1, 0x65, 0, 0, 4]),
        )
        # Consecutive zeros: 00 00 00 00 -> 00 00 03 00 00
        self.assertEqual(
            avc_atlas.nal(0x65, bytes([0, 0, 0, 0])),
            bytes([0, 0, 0, 1, 0x65, 0, 0, 3, 0, 0]),
        )
        self.assertEqual(avc_atlas.PPS, bytes.fromhex("0000000168ca8f20"))

    def test_demo_startup_bit_exact(self):
        demo = Path(__file__).resolve().parent.parent / "demo" / "puppet_demo.h264"
        raw = demo.read_bytes()
        r = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(demo),
                "-vframes",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-f",
                "rawvideo",
                "pipe:1",
            ],
            check=True,
            capture_output=True,
        )
        refs = np.frombuffer(r.stdout, np.uint8).reshape(2, avc.FRAME)
        atlas, neutral = avc.blockify(refs)
        rebuilt = avc.startup(atlas, neutral)
        self.assertEqual(len(rebuilt), 197682)
        self.assertEqual(raw[: len(rebuilt)], rebuilt)


if __name__ == "__main__":
    unittest.main()

import subprocess
import unittest

import numpy as np

import avc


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


if __name__ == "__main__":
    unittest.main()

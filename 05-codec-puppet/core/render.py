"""Serialize audio predictions, then independently check and visualize the decoded stream."""

import json
import subprocess
import wave

import numpy as np
from PIL import Image

import avc
from mux import mux


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def audio_slice(src, dst, start, count):
    with wave.open(str(src), "rb") as f, wave.open(str(dst), "wb") as g:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000, 1, 2)
        f.setpos(start * 640)
        g.setparams(f.getparams())
        buf = f.readframes(count * 640)
        assert len(buf) == 1280 * count
        g.writeframes(buf)


def emit(dst, mb, fields, atlas, portrait, preds, start):
    """Actual generator: no per-frame pixel assembly or encoder."""
    syntax = [avc.commands(mb, t) for t in fields]
    trace = {"fps": 25, "holdout_start": start, "mb_indices": mb.tolist(), "frames": []}
    raw = dst / "puppet_demo.h264"
    with raw.open("wb") as f:
        startup = f.write(avc.startup(atlas, portrait))
        for index, k in enumerate(preds):
            code, vectors = syntax[k]
            size = f.write(avc.picture(index, code))
            trace["frames"].append(
                {
                    "p_index": index,
                    "source_index": index + start,
                    "tiles": fields[k].tolist(),
                    "bytes": size,
                    "mv_qpel": vectors,
                    "field": int(k),
                }
            )
    trace["startup_bytes"] = startup
    dump(dst / "frame_trace.json", trace)
    return trace


def rgb(frames):
    r = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-s",
            "256x256",
            "-i",
            "-",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        input=frames.tobytes(),
        capture_output=True,
        check=True,
    )
    return np.frombuffer(r.stdout, np.uint8).reshape(-1, 256, 256, 3)


def check(dst, trace, atlas, portrait):
    raw = dst / "puppet_demo.h264"
    video = dst / "puppet_demo_with_audio.mp4"
    count = len(trace["frames"])
    mb = trace["mb_indices"]
    parsed = 0
    with raw.open("rb") as f:
        f.seek(trace["startup_bytes"])
        for info in trace["frames"]:
            p = f.read(info["bytes"])
            parsed += avc.verify_p(p, info["p_index"], mb, info["tiles"])
        assert f.read() == b""
    assert parsed == count * len(mb)
    # Byte oracle uses planar array copies, independent of MVD or syntax.
    expected = np.broadcast_to(portrait, (count + 2, 256, 384)).copy()
    expected[0] = atlas
    expected[2:, mb] = atlas[np.array([i["tiles"] for i in trace["frames"]])]
    expected = avc.raw(expected)
    for path, truth in ((raw, expected), (video, expected[2:])):
        out = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "warning",
                "-xerror",
                "-threads",
                "3",
                "-i",
                str(path),
                "-map",
                "0:v:0",
                "-pix_fmt",
                "yuv420p",
                "-vsync",
                "0",
                "-f",
                "rawvideo",
                "-",
            ],
            check=False,
            capture_output=True,
        )
        assert not out.stderr and out.returncode == 0, out.stderr
        frames = np.frombuffer(out.stdout, np.uint8).reshape(-1, avc.FRAME)
        assert truth.shape == frames.shape, (path, truth.shape, frames.shape)
        assert np.array_equal(truth, frames), np.count_nonzero(truth != frames)
    streams = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(video)]
        )
    )["streams"]
    assert [s["codec_name"] for s in streams] == ["h264", "aac"]
    assert all(
        float(s["start_time"]) == 0 and abs(float(s["duration"]) - count / 25) < 0.001
        for s in streams
    )
    assert streams[0]["avg_frame_rate"] == "25/1"
    for img, name in zip(rgb(expected[:2]), ("atlas_reference", "neutral_reference")):
        Image.fromarray(img).save(dst / (name + ".png"))
    contact = rgb(frames[np.linspace(0, count - 1, 16, dtype=int)])
    Image.fromarray(
        contact.reshape(4, 4, 256, 256, 3).transpose(0, 2, 1, 3, 4).reshape(1024, 1024, 3)
    ).save(dst / "contact_sheet.png")
    sizes = [info["bytes"] for info in trace["frames"]]
    return frames, {
        "p_frames": count,
        "p_seconds": count / 25,
        "startup_bytes": trace["startup_bytes"],
        "mean_p_bytes": float(np.mean(sizes)),
        "p_kbps": sum(sizes) * 0.2 / count,
        "total_video_kbps": raw.stat().st_size * 0.2 / count,
        "p_explicit_blocks": parsed,
        "p_skip_blocks": count * 256 - parsed,
        "p_nonzero_residuals": 0,
        "decoder_warnings": 0,
        "decoder_errors": 0,
        "raw_verified_bytes": expected.nbytes,
        "mismatched_bytes": 0,
        "mp4_visible_frames": len(frames),
        "mp4_video_copy": True,
        "mp4_audio_seconds": float(streams[1]["duration"]),
    }


def render(dst, src, start, mb, fields, atlas, portrait, preds):
    trace = emit(dst, mb, fields, atlas, portrait, preds, start)
    audio_slice(src, dst / "holdout.wav", start, len(preds))
    mux(dst / "puppet_demo.h264", dst / "holdout.wav", dst / "puppet_demo_with_audio.mp4")
    return check(dst, trace, atlas, portrait)

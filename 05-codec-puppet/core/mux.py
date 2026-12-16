"""MP4 video stream copy. Timestamp references at -80 and -40 ms as preroll."""

import subprocess as sp


def mux(raw, audio, out):
    sp.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "warning",
            "-y",
            "-i",
            str(raw),
            "-channel_layout",
            "mono",
            "-i",
            str(audio),
            "-c:v",
            "copy",
            "-bsf:v",
            "setts=ts=(N-2)*48000",
            "-video_track_timescale",
            "1200000",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            "-avoid_negative_ts",
            "disabled",
            "-use_editlist",
            "1",
            "-movflags",
            "+faststart",
            str(out),
        ],
        check=True,
    )

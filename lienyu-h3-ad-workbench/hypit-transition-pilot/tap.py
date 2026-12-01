#!/usr/bin/env python3
"""Save Chromium's PNG stream verbatim, then forward it to native FFmpeg."""

import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    settings = json.loads(Path(__file__).with_name("tap-config.json").read_text())
    arguments = sys.argv[1:]
    ffmpeg = settings["ffmpeg"]
    if not (
        "image2pipe" in arguments and "pipe:0" in arguments and "libx264" in arguments
    ):
        os.execv(ffmpeg, [ffmpeg, *arguments])
    root = Path(settings["capture"])
    (root / "native-encode-argv.json").write_text(
        json.dumps(arguments, indent=2) + "\n"
    )
    child = subprocess.Popen([ffmpeg, *arguments], stdin=subprocess.PIPE)
    assert child.stdin is not None
    with (root / "browser.pngstream").open("xb") as copy, child.stdin as pipe:
        while chunk := sys.stdin.buffer.read(1024 * 1024):
            copy.write(chunk)
            pipe.write(chunk)
    return child.wait()


if __name__ == "__main__":
    raise SystemExit(main())

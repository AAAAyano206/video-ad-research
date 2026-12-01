"""Used as a profile-local FFmpeg executable. Save the incoming PNG bytes verbatim."""

import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    settings = json.loads(Path(__file__).with_name("tap-config.json").read_text())
    args = sys.argv[1:]
    ffmpeg = settings["ffmpeg"]
    if not ("image2pipe" in args and "pipe:0" in args and "libx264" in args):
        os.execv(ffmpeg, [ffmpeg, *args])
    root = Path(settings["capture"])
    (root / "native-encode-argv.json").write_text(json.dumps(args))
    child = subprocess.Popen([ffmpeg, *args], stdin=subprocess.PIPE)
    with (root / "browser.pngstream").open("xb") as copy, child.stdin as pipe:
        while chunk := sys.stdin.buffer.read(1024 * 1024):
            copy.write(chunk)
            pipe.write(chunk)
    return child.wait()


if __name__ == "__main__":
    sys.exit(main())

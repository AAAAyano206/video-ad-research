"""Materialized as a work-local FFmpeg launcher for the paint preview runtime."""

import json
import os
import sys
from pathlib import Path


backend = __REAL_FFMPEG__
receipt = __LOG_FILE__
crf = __CRF__
args = sys.argv[1:]
target = Path(args[-1]) if args else Path(".")
operation = next((kind for kind, output in (("normalize", "visual.mp4"), ("transform", "transformed.mp4"))
                  if target.name == output and target.parent.name.startswith(f"hypit-media-{kind}-")), None)
encoder_flags = ("-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p")
known_stage = any(tuple(args[i:i + len(encoder_flags)]) == encoder_flags for i in range(len(args)))
if operation and known_stage and "-crf" not in args and "-qp" not in args:
    args[-1:-1] = ["-crf", str(crf)]
    event = json.dumps({"operation": operation, "crf": crf}) + "\n"
    with open(receipt, "ab", buffering=0) as log:
        log.write(event.encode())
os.execv(backend, [backend, *args])

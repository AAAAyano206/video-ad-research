"""Create or resume three original H3 shots for the native Hypit template."""

import json
import subprocess
import uuid
from pathlib import Path

from .modelarts import save
from .prompt_batch import get_master, sha
from .realcar_h3 import probe

SLOTS = ("intro", "hero", "outro")
DEFAULT_SPEC = Path(__file__).resolve().parents[1] / "evidence/native-delivery/source-plan.json"


def prepare_sources(root, spec=DEFAULT_SPEC):
    work = root / "sources"
    work.mkdir(exist_ok=True, parents=True)
    plan = json.loads(spec.read_text())
    if set(plan) != set(SLOTS):
        raise ValueError("Mother plan must define intro, hero and outro")
    for slot in ("hero", "intro", "outro"):
        target = work / f"{slot}.mp4"
        receipt = work / f"{slot}-receipt.json"
        entry = plan[slot]
        seed, prompt = entry["seed"], entry["prompt"]
        task = uuid.uuid5(uuid.NAMESPACE_URL, f"native-delivery/32/6s/{slot}/{seed}/{prompt}")
        if not target.is_file() or not receipt.is_file():
            staging = work / str(task)
            staging.mkdir(exist_ok=True)
            result = get_master(staging, {"seed": seed, "prompt": prompt, "seconds": 6},
                                lambda stage, msg, **items: print(f"{slot} · {msg}", flush=True))
            save(target, (staging / "master.mp4").read_bytes())
            save(receipt, {**result, "local_task": str(task)})
        result = json.loads(receipt.read_text())
        if (result["prompt"] != prompt or result["seed"] != seed or result["seconds"] != 6
                or result["graph_count"] != 1 or result["video_sha256"] != sha(target)
                or probe(target)["decoded_frames"] != 144):
            raise RuntimeError(f"Original H3 source differs from its bound plan: {slot}")
    reference = work / "hero-reference.mp4"
    if not reference.is_file():
        temporary = work / "hero-reference.part.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(work / "hero.mp4"),
                        "-map", "0:v:0", "-c:v", "copy", "-movflags", "+faststart", str(temporary)],
                       check=True, capture_output=True, timeout=20)
        temporary.replace(reference)
    return tuple(work / f"{slot}.mp4" for slot in SLOTS)

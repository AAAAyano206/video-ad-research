"""Make a native H3 Ref2VA reference still from frame 134 of the frozen master."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
import uuid


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDIO = ROOT / "h3-live-studio"
MASTER = ROOT / ".runtime/fresh100/sources/master.mp4"
MASTER_SHA = "8998bea8e1ef2fe29d63e5e7456c92a03e83f2d85520350dd56591026b980d7e"
PROMPT = (
    "Photorealistic premium car commercial frame that closely matches the camera angle, exact size, framing and "
    "seaside road of <Picture 1>. Keep the same silver front hood, headlamps, bumper, wheelbase, wheels, tires, "
    "side mirror, driver, glass reflections, coastal barrier, blue sea, road and light. Change only the rear cabin "
    "above the rear wheel into an elegant low two-door silver shooting brake. Extend the roof smoothly rearward "
    "to form a single clean silhouette and smaller rear quarter pane, with one coherent C-pillar and realistic black "
    "trim. The elongated roof tapers into the existing silver rear fender. Cabin shape remains attractive, in "
    "perspective and structurally credible. Fixed viewpoint, no camera or vehicle movement, one unbroken image."
)
BOOT = (
    "import json,sys; e=json.load(sys.stdin); ns={};"
    "exec(compile(e['common'],'native_ad_remote.py','exec'),ns);"
    "exec(compile(e['scoped'],'h3_reference_still_remote.py','exec'),ns);"
    "print(json.dumps(ns['scoped_reference'](e['payload'])))"
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def frame(path, index):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vf",
                                    f"select=eq(n\\,{index})", "-frames:v", "1", "-threads", "1",
                                    "-f", "image2pipe", "-c:v", "png", "-"], timeout=20)


def run(work, mode, anchor_path=None, prompt=None, anchor_kind=None, preceding_replay=None, worker=4,
        mother_frame=134, secondary=None, mother=None, mother_receipt=None):
    sys.path.insert(0, str(STUDIO))
    from engine.modelarts import save, ssh_argv

    master, master_sha = MASTER, MASTER_SHA
    source_receipt_sha = None
    if mother is not None:
        if mother_receipt is None:
            raise ValueError("A custom original H3 mother needs its video generation receipt")
        receipt_bytes = mother_receipt.read_bytes()
        receipt = json.loads(receipt_bytes)
        checkpoint = receipt.get("checkpoint", receipt.get("model", ""))
        master, master_sha = mother, receipt.get("video_sha256")
        if not checkpoint.startswith("minimax_h3_") or not master_sha:
            raise ValueError("A custom mother must match an original H3 video generation receipt")
        source_receipt_sha = sha(receipt_bytes)
    if sha(master.read_bytes()) != master_sha:
        raise ValueError("Input H3 mother changed")
    source = frame(master, mother_frame)
    if not source.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("The specified mother frame could not be extracted")
    work.mkdir(exist_ok=True, parents=True)
    save(work / f"source-f{mother_frame:03d}.png", source)
    data = anchor_path.read_bytes() if anchor_path else source
    state = {"master_sha256": master_sha, "anchor_sha256": sha(data), "anchor_frame": mother_frame,
             "anchor_seconds": mother_frame / 24, "extract_frame": 48, "seed": 2012134,
             "mode": mode, "prompt": prompt or PROMPT}
    if source_receipt_sha:
        state["source_h3_receipt_sha256"] = source_receipt_sha
    if worker != 4:
        state["worker"] = worker
    if preceding_replay:
        replay_bytes = preceding_replay.read_bytes()
        if not isinstance(json.loads(replay_bytes), dict):
            raise ValueError("The optional replay receipt must be a JSON object")
        state["preceding_replay_receipt_sha256"] = sha(replay_bytes)
    if anchor_path:
        if data == source:
            raise ValueError("Alternate anchor must be distinct from the default frame")
        state.update(anchor_kind=anchor_kind or "explicit alternate PNG condition", source_frame_sha256=sha(source))
    extra = secondary.read_bytes() if secondary else None
    if extra:
        state["secondary_reference_sha256"] = sha(extra)
    task = str(uuid.uuid5(uuid.NAMESPACE_URL, "native-h3-shopping-brake-reference/" + json.dumps(state, sort_keys=True)))
    job = work / (f"{mode}-request.json" if worker == 4 else f"{mode}-worker-{worker}-request.json")
    if job.is_file() and json.loads(job.read_text()) != {**state, "task": task}:
        raise ValueError("Local run directory is bound to a different reference request")
    save(job, {**state, "task": task})
    envelope = {"common": (STUDIO / "engine/native_ad_remote.py").read_text(),
                "scoped": (HERE / "remote.py").read_text(),
                "payload": {"task": task, "state": state, "source": base64.b64encode(data).decode()}}
    if extra:
        envelope["payload"]["secondary"] = base64.b64encode(extra).decode()
    cmd = '"$HOME/work/minimax-h3-deployment/venv/bin/python" -B -c ' + shlex.quote(BOOT)
    start = time.perf_counter()
    result = subprocess.run([*ssh_argv(), cmd], input=json.dumps(envelope).encode(), capture_output=True, timeout=340)
    if result.returncode:
        tail = result.stderr.decode(errors="replace").splitlines()
        raise RuntimeError((tail[-1] if tail else "ModelArts did not return a reference receipt")[:400])
    answer = json.loads(result.stdout)
    if "failure" in answer:
        save(work / f"{mode}-failure.json", answer["failure"])
        raise RuntimeError(f"Completed ModelArts graph failed: {answer['failure']['errors']}")
    bits = base64.b64decode(answer["data"], validate=True)
    receipt = answer["receipt"]
    if (not all(receipt.get(k) == v for k, v in state.items()) or receipt["output_sha256"] != sha(bits)
            or receipt["graph_count"] != 1 or receipt["worker"] != worker or not receipt["production_processes_unchanged"]):
        raise ValueError("The ModelArts receipt does not match the bound source and output")
    if mode == "mp4":
        clip = work / "reference-native.mp4"
        save(clip, bits)
        bits = frame(clip, state["extract_frame"])
    if not bits.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("The reference image is not PNG")
    save(work / "reference.png", bits)
    receipt.update(reference_png_sha256=sha(bits), local_transfer_wall_seconds=round(time.perf_counter()-start, 3),
                   source_kind="original H3 Ref2VA image-conditioned video-model frame",
                   new_reference_model_calls=1, isolated_weights_modified=False)
    save(work / "receipt.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / ".runtime/h3-reference-stills")
    parser.add_argument("--mode", choices=("png", "mp4"), default="png")
    parser.add_argument("--anchor", type=Path, help="alternate prepared reference PNG")
    parser.add_argument("--anchor-kind", help="provenance label describing the alternate PNG")
    parser.add_argument("--prompt", help="target reference instructions")
    parser.add_argument("--preceding-replay", type=Path, help="optional prior-run evidence for exact replay binding")
    parser.add_argument("--worker", type=int, choices=(2, 4), default=4)
    parser.add_argument("--mother-frame", type=int, default=134, choices=range(144), metavar="0..143")
    parser.add_argument("--mother", type=Path, help="Alternate video generated by the original H3 model.")
    parser.add_argument("--mother-receipt", type=Path, help="Matching original H3 video generation receipt.")
    parser.add_argument("--secondary-reference", type=Path, help="Second genuine reference PNG, after the layout anchor.")
    cli = parser.parse_args()
    if (cli.anchor or cli.secondary_reference) and not cli.prompt:
        parser.error("custom anchors and additional references require --prompt")
    if cli.anchor_kind and cli.anchor is None:
        parser.error("--anchor-kind requires --anchor")
    if bool(cli.mother) != bool(cli.mother_receipt) or (cli.mother and not cli.prompt):
        parser.error("Alternate mothers require --mother, --mother-receipt and --prompt")
    run(cli.out, cli.mode, cli.anchor, cli.prompt, cli.anchor_kind, cli.preceding_replay, cli.worker,
        cli.mother_frame, cli.secondary_reference, cli.mother, cli.mother_receipt)

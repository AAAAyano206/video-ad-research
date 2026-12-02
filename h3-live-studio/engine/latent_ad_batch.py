"""Factorized, text-free video latent edits for the coastal H3 advertisement."""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shlex
import struct
import subprocess

import numpy as np

from .modelarts import save, ssh_argv
from .native_ad_hypit import build_variant, close_runtime, prepare_master
from .native_ad_plan import plan

ENGINE = Path(__file__).resolve().parent
STUDIO = ENGINE.parent
SOURCE = STUDIO / ".runtime/archive/native-delivery/32"
RESULT = STUDIO / ".runtime/archive/latent-vae-delivery/34"
REMOTE = ENGINE / "latent_vae_remote.py"
BOOTSTRAP = (
    'import json,sys; e=json.load(sys.stdin); ns={};'
    'exec(compile(e["code"],"latent_vae_remote.py","exec"),ns);'
    'print(json.dumps(ns["remote"](e["payload"])))'
)
DONORS = {
    "reference": 5,
    "suv": 15,
    "pickup": 25,
    "wagon": 35,
    "sedan": 45,
    "blue": 1,
    "red": 3,
    "green": 7,
    "black": 9,
    "stone": 6,
    "suv_stone": 16,
    "pickup_stone": 26,
    "wagon_stone": 36,
    "sedan_stone": 46,
    "blue_stone": 2,
    "red_stone": 4,
    "green_stone": 8,
    "black_stone": 10,
}
SHAPE = (1, 24, 47, 16, 24)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def vae_job(operation, source, outputs, worker):
    outputs.mkdir(parents=True, exist_ok=True)
    data = source.read_bytes()
    result = outputs / ("code.latent" if operation == "encode" else "hero.mp4")
    receipt = outputs / (operation + ".json")
    if receipt.is_file() and result.is_file():
        value = json.loads(receipt.read_text())
        if value["input_sha256"] == sha(data) and value["output_sha256"] == sha(result.read_bytes()):
            return result, value
        raise RuntimeError(f"Cached H3 output differs from its saved input: {outputs}")
    payload = {"operation": operation, "worker": worker, "source": base64.b64encode(data).decode()}
    process = subprocess.run([*ssh_argv(), shlex.join(["python3", "-c", BOOTSTRAP])],
                             input=json.dumps({"code": REMOTE.read_text(), "payload": payload}),
                             text=True, capture_output=True, timeout=270)
    if process.returncode:
        raise RuntimeError(process.stderr)
    envelope = json.loads(process.stdout)
    value = envelope["receipt"]
    video = base64.b64decode(envelope["result"], validate=True)
    if value["input_sha256"] != sha(data) or value["output_sha256"] != sha(video):
        raise RuntimeError("H3 output transport fingerprint mismatch")
    save(result, video)
    save(receipt, value)
    return result, value


def prepare_clip(source, target):
    if not target.is_file():
        temporary = target.with_suffix(".part.mp4")
        # H3 VAE encodes 17k+5 frames. Preserve the first 144 real frames.
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
                        "-an", "-vf", "tpad=stop_mode=clone:stop=14", "-frames:v", "158",
                        "-c:v", "libx264", "-crf", "12", str(temporary)], check=True, timeout=20)
        temporary.replace(target)


def read_latent(path):
    data = path.read_bytes()
    offset = 8 + struct.unpack_from("<Q", data)[0]
    tensor = json.loads(data[8:offset])["latent_tensor"]
    begin, end = tensor["data_offsets"]
    if tensor["dtype"] != "F32" or tuple(tensor["shape"]) != SHAPE:
        raise ValueError(f"Unsupported H3 latent: {tensor}")
    return np.frombuffer(data[offset+begin:offset+end], dtype="<f4").reshape(SHAPE)


def save_latent(path, tensor):
    if tensor.shape != SHAPE or not np.isfinite(tensor).all():
        raise ValueError("Invalid video latent")
    data = np.asarray(tensor, dtype="<f4", order="C").tobytes()
    meta = {
        "latent_format_version_0": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]},
        "latent_tensor": {"dtype": "F32", "shape": list(SHAPE), "data_offsets": [0, len(data)]},
    }
    header = json.dumps(meta, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    save(path, struct.pack("<Q", len(header)) + header + data)


def prepare_basis(root, source):
    files = {"mother": source / "sources/hero.mp4"}
    for key, index in DONORS.items():
        variant = f"variant-{index:03d}/hero.mp4"
        retake = source / "retry-edits" / variant
        files[key] = retake if index in (2, 10) and retake.is_file() else source / "edits" / variant

    def lane(worker, keys):
        finished = {}
        for key in keys:
            directory = root / "basis" / key
            directory.mkdir(parents=True, exist_ok=True)
            padded = directory / "encoder-input.mp4"
            prepare_clip(files[key], padded)
            latent, receipt = vae_job("encode", padded, directory, worker)
            finished[key] = receipt | {"basis_source_sha256": sha(files[key].read_bytes())}
            print(f"encode {key} {receipt['prompt_id']} {receipt['seconds']} s", flush=True)
        return finished

    names = list(files)
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(lane, n+2, names[n::3]) for n in range(3)]
        receipts = {}
        for task in as_completed(tasks):
            receipts.update(task.result())
    save(root / "basis" / "receipts.json", receipts)
    return {key: read_latent(root / "basis" / key / "code.latent") for key in files}


def softness():
    """A feathered protection region for the centered coastal vehicle framing."""
    y, x = np.mgrid[:SHAPE[-2], :SHAPE[-1]].astype(np.float32)
    distance = np.maximum(np.abs(x - 11.5) / 9.6, np.abs(y - 9.4) / 4.1)
    return (np.clip((1.4-distance)/.53, 0, 1)**2)[None, None, None]


def edit_latent(basis, row):
    """Apply the trained-shot body, paint and setting differences separately."""
    mask = softness()
    anchor = basis["mother"]
    vehicle, paint = row["vehicle_id"], row["paint_id"]
    stone = row["environment_id"] == "stone"
    suffix = "_stone" if stone else ""
    reference = basis["stone" if stone else "reference"]
    body = reference if vehicle == "coupe" else basis[vehicle + suffix]
    # Fit the vehicle against the relevant setting. An independent setting
    # subtraction introduced a second car outline on wet-road combinations.
    weight = .9 + .1 * mask if stone else mask
    result = anchor + weight * (body - anchor)
    if paint != "silver":
        color_delta = basis[paint + suffix] - reference
        result += .79 * mask**2 * color_delta
    return result


def smooth_colour(delta):
    padded = np.pad(delta, ((0, 0), (0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    axis = (1, 2, 1)
    return sum(padded[..., y:y+16, x:x+24] * (axis[y] * axis[x] / 16)
               for y in range(3) for x in range(3))


def refine_stone_colour(basis, row):
    """Reduce geometry changes carried by the color direction on dark wet roads."""
    delta = basis[row["paint_id"] + "_stone"] - basis["stone"]
    unchanged_paint = edit_latent(basis, row | {"paint_id": "silver"})
    return unchanged_paint + .9 * softness()**2 * smooth_colour(smooth_colour(delta))


def decode_mother(root, source):
    latent = root / "basis/mother/code.latent"
    silent, value = vae_job("decode", latent, root / "mother", 4)
    with_audio = root / "mother/hero-with-original-audio.mp4"
    if not with_audio.is_file():
        temporary = with_audio.with_suffix(".part.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(silent), "-i",
                        str(source / "sources/hero.mp4"), "-map", "0:v", "-map", "1:a",
                        "-c", "copy", "-t", "6", str(temporary)], check=True, timeout=20)
        temporary.replace(with_audio)
    return with_audio, value


def decode_orders(root, basis, rows):
    def lane(items, worker):
        records = []
        for row in items:
            directory = root / "edits" / row["id"]
            directory.mkdir(parents=True, exist_ok=True)
            latent = directory / "edited.latent"
            save_latent(latent, edit_latent(basis, row))
            _, receipt = vae_job("decode", latent, directory, worker)
            records.append(receipt)
            print(f"decode {row['id']} {receipt['prompt_id']} {receipt['seconds']} s", flush=True)
        return records

    with ThreadPoolExecutor(max_workers=3) as pool:
        for batch in [pool.submit(lane, rows[n::3], n+2) for n in range(3)]:
            batch.result()


def compose_orders(root, source, mother, rows):
    final = root / "final"
    record = prepare_master(final, source / "sources/intro.mp4", mother, source / "sources/outro.mp4")
    print(f"Hypit master {record['build_id']}", flush=True)
    save(final / "master-receipt.json", record)
    try:
        def assemble(row):
            key = row["id"]
            shot = root / f"edits/{key}/hero.mp4"
            receipt = build_variant(final, key, shot)
            print(f"Hypit {key} {receipt['build_id']} · {receipt['protected_identical_frames']}/288", flush=True)
            return receipt
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(assemble, rows))
    finally:
        close_runtime(final)


def refine_orders(root, basis, rows):
    final = root / "final"
    selected = {}
    for worker, row in enumerate(rows, 2):
        key = row["id"]
        if row["environment_id"] != "stone" or row["paint_id"] == "silver":
            raise ValueError(f"Expected a colored stone-wall order: {key}")
        folder = root / "color-rework" / key
        folder.mkdir(parents=True, exist_ok=True)
        latent = folder / "edited.latent"
        save_latent(latent, refine_stone_colour(basis, row))
        shot, _ = vae_job("decode", latent, folder, 2 + (worker - 2) % 3)
        build_key = f"variant-{row['index'] + 100:03d}"
        result = build_variant(final, build_key, shot)
        selected[key] = build_key
        print(f"Retake {key} {result['build_id']}", flush=True)
    save(root / "selected-retakes.json", selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULT)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--orders", nargs="+", type=int, metavar="N")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--decode-only", action="store_true")
    mode.add_argument("--refine-stone-colour", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    rows = [row for row in plan() if not args.orders or row["index"] in args.orders]
    if args.orders and len(rows) != len(set(args.orders)):
        parser.error("orders must be unique numbers from 1 to 50")
    basis = prepare_basis(root, args.source)
    if args.refine_stone_colour:
        if not args.orders:
            parser.error("--refine-stone-colour requires explicit orders")
        try:
            refine_orders(root, basis, rows)
        finally:
            close_runtime(root / "final")
        return
    mother, _ = decode_mother(root, args.source)
    decode_orders(root, basis, rows)
    if not args.decode_only:
        compose_orders(root, args.source, mother, rows)


if __name__ == "__main__":
    main()

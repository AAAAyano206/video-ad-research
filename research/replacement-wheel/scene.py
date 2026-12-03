"""Test registered guides against the frozen H3 shot and export one Hypit candidate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from run import FROZEN_MASTER, SIZE, deliver, digest, dump, high, native_part, part_picture, prepare_master


def draw_comparison(path, sequences, frame_ids, crop):
    width, row_height = 398, 294
    canvas = Image.new("RGB", (25 + width * len(sequences), 57 + row_height * len(frame_ids)), "#eef4f7")
    draw = ImageDraw.Draw(canvas)
    font_path = "/System/Library/Fonts/Hiragino Sans GB.ttc"
    header = ImageFont.truetype(font_path, 21)
    small = ImageFont.truetype(font_path, 16)
    for column, (caption, sequence) in enumerate(sequences.items()):
        x = 15 + width * column
        draw.text((x, 13), caption, font=header, fill="#19394d")
        for row, frame in enumerate(frame_ids):
            y = 50 + row_height * row
            image = Image.fromarray(sequence[frame])
            large = image.crop(crop)
            large.thumbnail((width - 17, 157), Image.Resampling.LANCZOS)
            canvas.paste(large, (x, y))
            image.thumbnail((151, 101), Image.Resampling.LANCZOS)
            canvas.paste(image, (x, y + 162))
            if not column:
                draw.text((x + 170, y + 195), f"{frame/24:.2f} 秒", font=small, fill="#325464")
    canvas.save(path, quality=95, subsampling=0)


def picture_measurement(original, edited, guide, support, guards):
    delta = np.abs(edited.astype(np.int16) - original).mean(axis=-1)
    after = np.abs(edited.astype(np.int16) - guide).mean(axis=-1)
    before = np.abs(original.astype(np.int16) - guide).mean(axis=-1)

    def summarize(field, footprints):
        rows = [float(np.mean(value[pick])) for value, pick in zip(field, footprints, strict=True) if pick.any()]
        return {"frames": len(rows), "median_frame_rgb_mae": float(np.median(rows)),
                "p95_frame_rgb_mae": float(np.percentile(rows, 95))} if rows else {"frames": 0}

    return {"source_to_guide": summarize(before, support), "candidate_to_guide": summarize(after, support),
            "candidate_to_source_in_edit": summarize(delta, support),
            "candidate_to_source_in_protected": {name: summarize(delta, mask) for name, mask in guards.items()}}


def run(work, controls, name, frames, crop, strength, detail, master=FROZEN_MASTER, worker=None):
    cv2.setNumThreads(2)
    work.mkdir(parents=True, exist_ok=True)
    meta = json.loads(controls.with_name("control.json").read_text())
    if meta["source_sha256"] != master[1] or meta["controls_sha256"] != digest(controls):
        raise ValueError("The control fields must be registered to the frozen original H3 shot.")
    master_path = prepare_master(work, master)[0]
    if meta["sized_source_sha256"] != digest(master_path):
        raise ValueError("The control fields were measured on a different prepared comparison.")
    original = high.read(master_path)
    with np.load(controls, allow_pickle=False) as data:
        guide, matte = data["guide"], data["matte"]
        guards = {key.removeprefix("guard_"): data[key] > 0 for key in data.files if key.startswith("guard_")}
    if guide.shape != (*SIZE, 3) or guide.dtype != np.uint8 or matte.shape != SIZE or not guards:
        raise ValueError("Guide, matte, and protected regions must match the same 144 frames.")
    if not all(mask.shape == SIZE and mask.any() and not np.any(mask & (matte > 0)) for mask in guards.values()):
        raise ValueError("An edit overlaps its protected geometry.")
    if not (matte > .6).any() or not np.array_equal(guide[matte == 0], original[matte == 0]):
        raise ValueError("Registered guide changes must stay inside the editable geometry.")
    native = native_part(work, original, {name: guide}, matte, strength=strength, master_sha=master[1],
                         preferred_worker=worker)
    native_key = f"{name}-isolated"
    pure = part_picture(original, matte, native[f"{name}-latent-only"])
    isolated = part_picture(original, matte, native[native_key])
    selected = part_picture(original, matte, native[native_key], guide, detail) if detail else isolated
    support = matte > .6
    arms = {"latent_only": pure, "isolated": isolated}
    if detail:
        arms["isolated_with_guide_detail"] = selected
    pre = {key: picture_measurement(original, arm, guide, support, guards) for key, arm in arms.items()}
    candidate = work / f"{name}.mp4"
    high.output(candidate, selected, 0)
    dump(work / "candidates.json", {name: {"sha256": digest(candidate), "native_decode": native_key,
                                         "highpass_guide_share": detail}})
    receipt = deliver(work, candidate, work / "delivery", master)
    delivered_master, delivered_candidate = (high.read(work / "delivery" / f"{key}.mp4")
                                              for key in ("master", "replacement"))
    if delivered_candidate.shape != original.shape or not receipt["audio"]["pcm_identical_to_source"]:
        raise ValueError("Hypit changed the original frame sequence length or audio samples.")
    stats = {"original_master_sha256": master[1], "controls_sha256": digest(controls),
             "controls": meta, "editable_core_frames": int(np.count_nonzero(support.any(axis=(1, 2)))),
             "pre_encode_ablation": pre, "outside_edit_pixels_changed_before_encoding": 0,
             "actual_hypit_delivery": picture_measurement(delivered_master, delivered_candidate, guide, support, guards),
             "native": json.loads((work / "native.json").read_text()), "hypit": receipt}
    dump(work / "summary.json", stats)
    draw_comparison(work / "comparison.jpg", {"原 H3 母版": delivered_master,
                                              "结构参考": guide, "Hypit 实际交付": delivered_candidate}, frames, crop)
    print(json.dumps(stats["actual_hypit_delivery"], ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--controls", type=Path)
    stage.add_argument("--prepare-master", action="store_true")
    parser.add_argument("--name")
    parser.add_argument("--master", type=Path)
    parser.add_argument("--master-receipt", type=Path)
    parser.add_argument("--worker", type=int, choices=(2, 4), help="Use only this eligible research worker.")
    parser.add_argument("--frames", nargs="+", type=int, default=[24, 83, 134])
    parser.add_argument("--crop", nargs=4, type=int, default=(0, 0, 576, 384))
    parser.add_argument("--strength", type=float, default=1.10)
    parser.add_argument("--detail", type=float, default=0.)
    args = parser.parse_args()
    if bool(args.master) != bool(args.master_receipt) or (args.controls and not args.name):
        parser.error("Custom sources require --master and --master-receipt. Edits require --name.")
    master = FROZEN_MASTER
    if args.master:
        receipt = json.loads(args.master_receipt.read_text())
        checkpoint = receipt.get("checkpoint", receipt.get("model", ""))
        fingerprint = receipt.get("video_sha256")
        if not (checkpoint.startswith("minimax_h3_") and fingerprint == digest(args.master)):
            parser.error("The original H3 source does not match its model receipt.")
        master = (args.master.resolve(), fingerprint)
    if args.prepare_master:
        print(prepare_master(args.work.resolve(), master)[0])
        raise SystemExit(0)
    if not 0 < args.strength <= 1.5 or not 0 <= args.detail <= 1 or not all(0 <= i < SIZE[0] for i in args.frames):
        parser.error("Edit strength, detail share or comparison frames are out of range.")
    run(args.work.resolve(), args.controls.resolve(), args.name, args.frames, args.crop, args.strength, args.detail,
        master, args.worker)

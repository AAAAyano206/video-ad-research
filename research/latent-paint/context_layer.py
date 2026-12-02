"""Apply only upper-frame or wall-area deltas from matched H3 vehicle latents."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from run import CASES, HERE, SHAPE, SOURCE_TIMES, digest, read_latent, read_video, save_latent, vae_job


CASES_TO_COMPARE = {12: (15, 16), 24: (25, 26)}
ARMS = ("sky", "wall")


def masks(case, frame, width, height):
    scale_x, scale_y = width / 129, height / 86
    paint, glass, front, rear = [
        [np.interp(frame, SOURCE_TIMES, values) for values in np.asarray(landmarks_part).T]
        for landmarks_part in zip(*CASES[case][3])
    ]
    left = min(paint[0], front[0]-front[2], rear[0]-rear[2]) - 5
    right = max(paint[2], front[0]+front[2], rear[0]+rear[2]) + 5
    top = glass[1] - 5
    bottom = max(paint[3], front[1]+front[2], rear[1]+rear[2]) + 3
    guard = Image.new("L", (width, height))
    ImageDraw.Draw(guard).rectangle((left*scale_x, top*scale_y, right*scale_x, bottom*scale_y), fill=255)
    sky = Image.new("L", (width, height))
    ImageDraw.Draw(sky).rectangle((0, 0, width, 29*scale_y), fill=255)
    wall = Image.new("L", (width, height))
    ImageDraw.Draw(wall).rectangle((0, 34*scale_y, width, 59*scale_y), fill=255)
    return np.asarray(guard), {
        "sky": np.minimum(np.asarray(sky), 255 - np.asarray(guard)),
        "wall": np.minimum(np.asarray(wall), 255 - np.asarray(guard)),
    }


def edit(case, source, donor, arm):
    mask = []
    for frame in np.linspace(0, 157, SHAPE[2]):
        _, regions = masks(case, frame, 384, 256)
        blurred = Image.fromarray(regions[arm]).filter(ImageFilter.GaussianBlur(3))
        mask.append(np.asarray(blurred.resize((SHAPE[-1], SHAPE[-2]), Image.Resampling.BOX),
                               dtype=np.float32) / 255)
    return source + np.asarray(mask)[None, None] * (donor-source)


def measures(case, src, target, candidate):
    records = []
    for f, (a, b, c) in enumerate(zip(src, target, candidate, strict=True)):
        keep, regions = masks(case, f, 384, 256)
        support = [np.asarray(regions[t]) > 0 for t in ARMS]
        a, b, c = [np.asarray(t, dtype=np.float32) for t in (a, b, c)]
        d_source = np.abs(c-a)
        d_target = np.abs(c-b)
        records.append([d_source[keep > 0].mean(), *(d_target[roi].mean() if roi.any() else np.nan for roi in support)])
    result = np.nanmean(records, axis=0)
    return dict(zip(("vehicle_roi_source_mae", "sky_roi_target_mae", "wall_roi_target_mae"),
                    [round(float(x), 3) for x in result], strict=True))


def comparison(path, stacks, cases):
    font_file = "/System/Library/Fonts/STHeiti Medium.ttc"
    title = ImageFont.truetype(font_file, 31, index=1)
    label = ImageFont.truetype(font_file, 22, index=1)
    small = ImageFont.truetype(font_file, 19, index=1)
    image = Image.new("RGB", (1320, 648), "#F1F5F6")
    d = ImageDraw.Draw(image)
    d.text((24, 22), "同一辆车的潜变量分区对照", font=title, fill="#153946")
    labels = ("暖色护栏原片", "暮色石墙供体", "仅改天空区", "仅改墙与地面边带")
    for j, label_text in enumerate(labels):
        d.text((24 + 325*j, 76), label_text, font=label, fill="#126A66")
    for i, (case, stack) in enumerate(stacks.items()):
        y = 111+i*252
        for j, (arm, frames) in enumerate(stack.items()):
            x = 24+j*325
            frame = Image.fromarray(frames[66])
            image.paste(frame.resize((305, 203), Image.Resampling.LANCZOS), (x, y))
            s = cases[str(case)]["arms"][arm]["metrics"]
            extra = ("SUV" if case == 12 else "皮卡") + "　"
            val = f"{extra}车区像素偏移 {s['vehicle_roi_source_mae']:.1f}"
            d.text((x, y+212), val, font=small, fill="#244B54")
    d.text((24, 625), "图取同一时刻 2.75 秒。车区为预先标记的矩形代理，指标按 144 帧计算。", font=small, fill="#48606B")
    image.save(path, quality=91, subsampling=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--scratch", required=True, type=Path)
    p.add_argument("--worker", type=int, default=3, choices=(2, 3, 4))
    p.add_argument("--output", type=Path, default=HERE / "results")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    facts, stacks = {}, {}
    for case, (source_id, target_id) in CASES_TO_COMPARE.items():
        source, match = [args.archive / "edits" / f"variant-{i:03d}" for i in (source_id, target_id)]
        from_clip, to_clip = [d / "hero.mp4" for d in (source, match)]
        src, target = [read_video(d) for d in (from_clip, to_clip)]
        base, donor = [read_latent(d / "edited.latent") for d in (source, match)]
        facts[str(case)] = {"orders": [source_id, target_id], "arms": {}}
        stack = {"source": src, "full": target}
        for arm in ARMS:
            folder = args.scratch / f"{case:03d}" / arm
            folder.mkdir(parents=True, exist_ok=True)
            latent = folder / "edited.latent"
            save_latent(latent, edit(case, base, donor, arm))
            print(f"ModelArts VAE decode {case:03d} {arm}", flush=True)
            decoded, receipt = vae_job("decode", latent, folder, args.worker)
            stack[arm] = read_video(decoded)
            facts[str(case)]["arms"][arm] = {"decode": {k: receipt[k] for k in (
                "model", "input_sha256", "output_sha256", "prompt_id", "seconds")}}
        for arm, frames in stack.items():
            entry = facts[str(case)]["arms"].setdefault(arm, {})
            if arm == "source":
                entry["video_sha256"] = digest(from_clip)
            if arm == "full":
                entry["video_sha256"] = digest(to_clip)
            entry["metrics"] = measures(case, src, target, frames)
        stacks[case] = stack
    result = {"scope": "Two vehicle families, single camera path and correlated time-of-day and physical setting",
              "frames_per_arm": 144, "new_decodes": 4, "new_text_tokens": 0, "new_denoiser_jobs": 0, "cases": facts}
    (args.output / "context.json").write_text(json.dumps(result, indent=2) + "\n")
    comparison(args.output / "context-comparison.jpg", stacks, facts)


if __name__ == "__main__":
    main()

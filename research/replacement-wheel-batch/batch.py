"""Build a same-master wheel catalog on original H3 VAE and native Hypit."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from catalog import CatalogWheel, FINISHES, STRUCTURES
from guide import PARTS, illumination, sample_rim
import run as native

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("wheel_part_review", HERE.parent / "replacement-wheel/review.py")
wheel_review = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(wheel_review)
RUNTIME = HERE.parents[1] / ".runtime"
PREVIOUS = RUNTIME / "replacement-wheel"
DEFAULT = RUNTIME / "replacement-wheel-batch"
POSES = PREVIOUS / "geometry/poses.json"
MATTES = PREVIOUS / "geometry/rim-mattes.npz"
MOTION = PREVIOUS / "motion-smoothed.json"
MODEL = "minimax_h3_video_vae_int8_convrot.safetensors"
PILOT = (12, 27, 46, 73)
STRENGTH = 1.13
DETAIL = .84
CRF = 1


def read(path):
    return json.loads(path.read_text())


def orders():
    return [
        (f"wheel-{row * len(FINISHES) + col + 1:03}", structure, finish)
        for row, structure in enumerate(STRUCTURES)
        for col, finish in enumerate(FINISHES)
    ]


def recipes():
    inputs = (HERE / "catalog.py", HERE.parent / "replacement-wheel/guide.py",
              HERE.parent / "replacement-wheel/material.py")
    sources = [inspect.getsource(method) for method in (Shot.__init__, Shot.render)]
    return hashlib.sha256("".join([*sources, *(native.digest(path) for path in inputs)]).encode()).hexdigest()


class Shot:
    def __init__(self, work):
        self.work = work
        plate, self.mother, self.sound = native.prepare_master(work)
        if native.digest(plate) != self.mother["outputs"][0]["source_sha256"]:
            raise ValueError("The sized comparison does not match the Hypit master receipt")
        self.plate = native.high.read(plate)
        self.size, self.poses = wheel_review.geometry(POSES)
        self.masks = wheel_review.read_masks(MATTES, self.size)
        self.matte = np.maximum(self.masks["front"], self.masks["rear"])
        self.motion = read(MOTION)["frames"]
        self.lineage = {
            "frozen_master_sha256": native.MASTER_SHA256,
            "sized_master_sha256": native.digest(plate),
            "poses_sha256": native.digest(POSES),
            "mattes_sha256": native.digest(MATTES),
            "motion_sha256": native.digest(MOTION),
        }
        if (read(POSES)["source_sha256"] != native.MASTER_SHA256
                or read(MOTION)["source_sha256"] != native.MASTER_SHA256
                or read(POSES)["mattes_sha256"] != self.lineage["mattes_sha256"]
                or [row["frame"] for row in self.motion] != list(range(native.high.N))):
            raise ValueError("The rim track and phase must derive from this precise master")
        exposure = dict(illumination(self.plate, self.masks))
        self.tiles = []
        for index, (pose, motion) in enumerate(zip(self.poses, self.motion, strict=True)):
            for wheel in PARTS:
                ys, xs = np.where(self.masks[wheel][index] > 0)
                if len(ys):
                    if not pose[wheel]["visible"]:
                        raise ValueError("Wheel matte covers an invisible wheel")
                    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
                    self.tiles.append((index, wheel, box, pose[wheel], motion[wheel], exposure[wheel][index]))

    def render(self, structure, finish):
        wheel = CatalogWheel(structure, finish)
        output = self.plate.copy()
        for index, name, region, pose, motion, exposure in self.tiles:
            x0, y0, x1, y1 = region
            rgb = sample_rim(wheel, pose, motion, exposure, region)
            original = self.plate[index, y0:y1, x0:x1].astype(np.float32)
            matte = self.masks[name][index, y0:y1, x0:x1, None]
            output[index, y0:y1, x0:x1] = np.rint(original + matte * (rgb - original)).clip(0, 255)
        if not np.array_equal(output[self.matte == 0], self.plate[self.matte == 0]):
            raise ValueError("Wheel guide overwrote source tire, arch or road pixels")
        return output


def guides(shot, selection, jobs):
    recipe_sha = recipes()

    def produce(row):
        key, structure, finish = row
        folder = shot.work / "native" / key
        folder.mkdir(parents=True, exist_ok=True)
        clip, receipt = folder / "reference.mp4", folder / "guide.json"
        provenance = shot.lineage | {"recipe_sha256": recipe_sha, "id": key,
                                     "structure": asdict(structure), "finish": asdict(finish)}
        provenance = json.loads(json.dumps(provenance))
        if clip.is_file() and receipt.is_file():
            recorded = read(receipt)
            if not all(recorded[key] == value for key, value in provenance.items()) or recorded["guide_sha256"] != native.digest(clip):
                raise ValueError(f"{key}: previous guide does not describe the exact current inputs")
            return recorded
        started = time.monotonic()
        pixels = shot.render(structure, finish)
        native.high.output(clip, pixels, 0, tail=14)
        recorded = provenance | {"guide_sha256": native.digest(clip),
                                 "kind": "procedurally shaded wheel guide registered to an original H3 master",
                                 "protected_pixels_changed_before_encoding": 0,
                                 "tail_padding_frames_for_h3": 14,
                                 "seconds": round(time.monotonic() - started, 3)}
        native.dump(receipt, recorded)
        print(f"Guide {key} generated in {recorded['seconds']}s", flush=True)
        return recorded

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return {row["id"]: row for row in pool.map(produce, selection)}


def catalog_image(shot):
    font = wheel_review.video_api.presentation_font(19)
    title = wheel_review.video_api.presentation_font(26)
    w, h, gutter = 105, 88, 140
    image = Image.new("RGB", (gutter + 10 * w + 18, 110 + 10 * h), "#f1f5f7")
    draw = ImageDraw.Draw(image)
    draw.text((17, 13), "轮毂变体目录   10 种结构 × 10 种材质", fill="#183447", font=title)
    draw.text((18, 53), "设计参考 · 正视图 · H3 VAE 处理前", fill="#32566c", font=font)
    for index, finish in enumerate(FINISHES):
        draw.text((gutter + index * w + 4, 84), finish.label, fill="#183447", font=font)
    s = np.linspace(-1.05, 1.05, 132, dtype=np.float32)
    u, v = np.meshgrid(s, s)
    radial = np.hypot(u, v)
    rendered = []
    for i, structure in enumerate(STRUCTURES):
        draw.text((18, 133 + i * h), structure.label, fill="#183447", font=font)
        for j, finish in enumerate(FINISHES):
            rgb = CatalogWheel(structure, finish).render(u, v, .11)
            rendered.append(rgb[radial <= .94])
            rgb[radial > 1.] = (241, 245, 247)
            tile = Image.fromarray(rgb.astype(np.uint8)).resize((84, 84), Image.Resampling.LANCZOS)
            image.paste(tile, (gutter + j * w + 9, 107 + i * h))
    min_distance, closest = min(
        (float(np.mean(np.abs(pixels - other))), (a + 1, b + 1))
        for a, pixels in enumerate(rendered) for b, other in enumerate(rendered[:a])
    )
    image.save(shot.work / "target-catalog.jpg", quality=94, subsampling=0)
    native.dump(shot.work / "orders.json", {
        "source": shot.lineage,
        "design_targets": 100, "rendered_videos": None, "catalog_design_is_a_control_not_a_final_frame": True,
        "minimum_pairwise_canonical_rgb_mae": min_distance, "nearest_target_pair": closest,
        "orders": [{"id": key, "structure": asdict(structure), "finish": asdict(finish)}
                   for key, structure, finish in orders()],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=DEFAULT)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=3)
    parser.add_argument("--ids", type=int, nargs="+", choices=range(1, 101))
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--catalog-only", action="store_true")
    args = parser.parse_args()
    if args.full and args.ids:
        parser.error("Use --full or explicit --ids")
    cv2.setNumThreads(1)
    shot = Shot(args.work.resolve())
    catalog_image(shot)
    if not args.catalog_only:
        selected = set(range(1, 101) if args.full else args.ids or PILOT)
        active = [row for index, row in enumerate(orders(), start=1) if index in selected]
        result = guides(shot, active, args.jobs)
        unique = len({row["guide_sha256"] for row in result.values()})
        if unique != len(active):
            raise ValueError("Two wheel orders produced the same registered video guide")
        label = "full" if args.full else "-".join(sorted(result))
        native.dump(shot.work / f"prepared-guides-{label}.json", {
            "scope": "NPU input guides; original H3 VAE and Hypit variants have separate receipts",
            "source": shot.lineage, "registered_144_frame_guides": len(result),
            "unique_guide_assets": unique,
            "all_guides_preserved_pixels_outside_masks_before_encoding":
                all(row["protected_pixels_changed_before_encoding"] == 0 for row in result.values()),
            "seconds_per_guide_median_including_cpu_and_input_codec": float(np.median(
                [row["seconds"] for row in result.values()]
            )),
            "guide_sha256": {key: row["guide_sha256"] for key, row in result.items()},
        })


if __name__ == "__main__":
    main()

"""Calibrate and compare local weather guides on the frozen coastal H3 shot."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from io import BytesIO
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
ROOT = RESEARCH.parent
sys.path.insert(0, str(RESEARCH / "replacement-weather"))
from control import encode, linear, texture  # noqa: E402
from scene import FROZEN_MASTER, digest, dump, high  # noqa: E402

RUNTIME = ROOT / ".runtime"
SIZED = RUNTIME / "replacement-body/hypit/mother-7q_pkw8e/sized-master.mp4"
FAR = RUNTIME / "replacement-environment/control/controls.npz"
FOG = RESEARCH / "replacement-weather/evidence"
FOG_CONTROL = RUNTIME / "replacement-weather/control/control.json"
RAIN = ROOT / "lienyu-h3-ad-workbench/r2/results/runs"
WEIGHTS = (.32, .47, .62, .79)
DOMAINS = {
    "horizon": (-3., 15., .39, .64, 1),
    "surface": (10., 12., .25, .62, 2),
    "lifted": (-24., 23., .28, .49, 1),
    "rolling": (-8., 36., .32, .35, 2),
    "broken": (-2., 27., .23, .44, 3),
}
POSITIONS = (.05, .28, .5, .72, .95)
AUDIT_FRAMES = (0, 24, 48, 72, 96, 120, 143)
PILOTS = ("mist-012", "mist-025", "mist-049", "mist-072", "mist-096")
FONT = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")


@dataclass(frozen=True)
class Recipe:
    id: str
    profile: str
    center_x_normalized: float
    peak_weight: float
    temporal_profile: str = "steady"


def recipes():
    return [
        Recipe(f"mist-{index:03d}", shape, center, strength)
        for index, (shape, center, strength) in enumerate(product(DOMAINS, POSITIONS, WEIGHTS), 1)
    ]


def movie_frame(video: Path, frame: int) -> np.ndarray:
    data = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(video), "-vf",
         f"select=eq(n\\,{frame})", "-frames:v", "1", "-threads", "1", "-f", "image2pipe", "-c:v", "png", "-"],
        timeout=20,
    )
    return np.array(Image.open(BytesIO(data)).convert("RGB"))


def audit_rain(source: np.ndarray, output: Path) -> list[dict]:
    """Wet-road donors are checked but never copied to the differently posed coast shot."""
    marks = ((12107, 134, (271, 198, 380, 249)),
             (12108, 134, (293, 204, 381, 244)),
             (12109, 134, (320, 206, 380, 250)))
    canvas = Image.new("RGB", (4 * 384, 281), "#eef4f7")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(FONT, 17)
    draw.text((9, 4), "原 H3 海岸干路母版", fill="#17394c", font=font)
    canvas.paste(Image.fromarray(source), (0, 25))
    result = []
    for index, (seed, frame, roi) in enumerate(marks, 1):
        base = RAIN / f"rainy-layby-{seed}--base"
        receipt, history = [json.loads((base / name).read_text()) for name in ("receipt.json", "history.json")]
        clip = base / "video.mp4"
        model = history["prompt"][2]["1"]["inputs"]["unet_name"]
        if (receipt["video_sha256"] != digest(clip) or receipt["prompt_id"] != history["prompt"][1]
                or not history["status"]["completed"] or not model.startswith("minimax_h3_")):
            raise ValueError(f"Rainy archive {seed} differs from its original H3 provenance.")
        picture = movie_frame(clip, frame)
        x0, y0, x1, y1 = roi
        road = picture[y0:y1, x0:x1]
        result.append({"seed": seed, "frame": frame, "road_roi_xyxy": list(roi),
                       "member": str(clip.relative_to(ROOT)), "video_sha256": digest(clip),
                       "receipt_sha256": digest(base / "receipt.json"), "model": model,
                       "road_rgb_median": np.median(road.reshape(-1, 3), axis=0).tolist(),
                       "road_highpass_luminance_std": float(np.std(texture(picture)[y0:y1, x0:x1])),
                       "scope": "different camera, car, surface and illumination; wet-road appearance reference only"})
        left = index * 384
        canvas.paste(Image.fromarray(picture), (left, 25))
        draw.text((left + 9, 4), f"原 H3 湿路供体 {seed}", fill="#17394c", font=font)
        draw.rectangle((left+x0, y0+25, left+x1, y1+25), outline="#f6c75e", width=2)
    canvas.save(output, quality=92, subsampling=0)
    return result


def load_inputs():
    far_meta = json.loads(FAR.with_name("control.json").read_text())
    fog_meta = json.loads(FOG_CONTROL.read_text())
    reference = FOG / "reference.png"
    reference_receipt = FOG / "receipt.json"
    if ((far_meta["source_sha256"], fog_meta["source_sha256"]) != (FROZEN_MASTER[1],)*2
            or digest(SIZED) != far_meta["sized_source_sha256"] or digest(FAR) != far_meta["controls_sha256"]
            or digest(FAR) != fog_meta["barrier_geometry_sha256"] or digest(reference) != fog_meta["reference_sha256"]
            or digest(reference_receipt) != fog_meta["reference_receipt_sha256"]):
        raise ValueError("The fog optical calibration, barrier geometry and source do not match.")
    with np.load(FAR, allow_pickle=False) as data:
        far = data["matte"]
        guards = {key: data[key] for key in data.files if key.startswith("guard_")}
    phase = np.array([row["registered_plate_x_shift_px"] for row in far_meta["rows"]], dtype=np.float32)
    horizon = np.array([row["source_horizon_y"] for row in far_meta["rows"]], dtype=np.float32)
    horizon = cv2.GaussianBlur(horizon[:, None], (1, 0), 0, sigmaY=2.)[:, 0]
    lights = linear(np.array(fog_meta["ambient_rgb"], dtype=np.float32))
    return far_meta, fog_meta, far, guards, phase, horizon, lights


def opacity(recipe, phase, horizon, support, frame_ids=None):
    offset, spread, width, independent, lobes = DOMAINS[recipe.profile]
    height, width_px = support.shape[1:3]
    y = np.arange(height, dtype=np.float32)[None, :, None]
    x = np.linspace(0, 1, width_px, dtype=np.float32)[None, None, :]
    registered = x - phase[:, None, None] / width_px
    distance = registered - recipe.center_x_normalized
    primary = np.exp(-.5 * (distance / width)**2)
    if lobes > 1:
        separation = np.where(distance > 0., 1., -1.)
        secondary = np.exp(-.5 * ((distance - .31 * separation) / (.60 * width))**2)
        primary = np.maximum(primary, (.49 if lobes == 2 else .76) * secondary)
    span = independent + (1. - independent) * primary
    shape = np.sin((registered - recipe.center_x_normalized) * (7. if lobes > 1 else 4.))
    elevation = y - (horizon[:, None, None] + offset + (spread*.24)*shape)
    profile = np.exp(-.5 * (elevation / spread)**2)
    # In linear light, Beer-Lambert extinction and veiling radiance share
    # a single amount. The spatial profile represents relative optical
    # depth, using the visible horizon and far support as depth proxies.
    clock = (np.arange(len(support)) if frame_ids is None else frame_ids) / (high.N-1)
    motion = {
        "steady": np.ones_like(clock),
        "approaching": .29 + 1.05*(clock*clock*(3.-2.*clock)),
        "clearing": 1.34 - 1.05*(clock*clock*(3.-2.*clock)),
    }[recipe.temporal_profile].astype(np.float32)
    tau = -np.log1p(-recipe.peak_weight) * motion[:, None, None]
    return -np.expm1(-tau * profile * span) * support


def target(recipe, source, source_linear, phase, horizon, support, lights, frame_ids=None):
    amount = opacity(recipe, phase, horizon, support, frame_ids)
    guide = encode(source_linear * (1. - amount[..., None]) + lights * amount[..., None])
    guide[support == 0] = source[support == 0]
    return guide, amount


def contact_sheet(path, source, pilots):
    labels = {
        "mist-012": "沿地平线的海雾带",
        "mist-025": "贴海面薄雾",
        "mist-049": "高起雾层",
        "mist-072": "厚层滚雾",
        "mist-096": "断续雾团",
    }
    columns = (("原 H3 母版", source), *((labels[key], frames) for key, frames in pilots.items()))
    canvas = Image.new("RGB", (len(columns) * 302 + 16, 600), "#edf3f6")
    draw = ImageDraw.Draw(canvas)
    heading = ImageFont.truetype(FONT, 19)
    row_font = ImageFont.truetype(FONT, 14)
    draw.text((8, 8), "天气结构引导 · 原 H3 光学参照，CPU 实测 · 待 ModelArts 成片验收", font=heading, fill="#19394d")
    for col, (title, frames) in enumerate(columns):
        x = 8 + 302*col
        draw.text((x, 41), title, font=heading, fill="#19394d")
        for row, (number, frame) in enumerate(zip((0, 72, 134), frames, strict=True)):
            top = 72 + 175*row
            draw.text((x, top), f"{number/24:.2f} 秒", font=row_font, fill="#19394d")
            img = Image.fromarray(frame).crop((0, 45, high.W, 326)).resize((290, 142), Image.Resampling.LANCZOS)
            canvas.paste(img, (x, top + 24))
    canvas.save(path, quality=94, subsampling=0)


def save_guide(folder, recipe, guide, support, qualifying_area_px, guards, far_meta, fog_meta):
    folder.mkdir(exist_ok=True, parents=True)
    archive = folder / "controls.npz"
    pending = archive.with_suffix(".pending.npz")
    # Fast lossless compression for independently reproducible full clip guides.
    with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=1) as output:
        for name, data in {"guide": guide, "matte": support, **guards}.items():
            with output.open(f"{name}.npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, data, allow_pickle=False)
    pending.replace(archive)
    dump(folder / "control.json", {
        "source_sha256": FROZEN_MASTER[1],
        "sized_source_sha256": far_meta["sized_source_sha256"],
        "controls_sha256": digest(archive),
        "barrier_geometry_sha256": far_meta["controls_sha256"],
        "h3_fog_reference_sha256": fog_meta["reference_sha256"],
        "recipe": asdict(recipe),
        "full_motion_frames": int(guide.shape[0]),
        "min_area_px_above_ten_percent_veil": qualifying_area_px,
        "scope": "far coastal fog only; no street precipitation or wet-road relighting",
    })


def sample_run(work, chosen):
    start = time.perf_counter()
    cv2.setNumThreads(2)
    work.mkdir(parents=True, exist_ok=True)
    far_meta, fog_meta, far, guards, phase, horizon, lights = load_inputs()
    source = high.read(SIZED)
    sample = np.asarray(AUDIT_FRAMES)
    source_linear = linear(source[sample])
    far_sample = far[sample]
    rain = audit_rain(movie_frame(FROZEN_MASTER[0], 134), work / "wet-road-donors.jpg")
    vectors = {}
    rows = {}
    for spec in recipes():
        guide, amount = target(spec, source[sample], source_linear, phase[sample], horizon[sample], far_sample, lights, sample)
        changed = np.any(guide != source[sample], axis=-1)
        if np.any(changed & np.logical_or.reduce([mask[sample] for mask in guards.values()])):
            raise ValueError(f"{spec.id} changed a protected pixel.")
        # Keep corresponding spatial structure and time points. Whole-frame
        # averages would wash out a narrow but visible fog bank.
        down = np.stack([cv2.resize(frame[:200], (72, 25), interpolation=cv2.INTER_AREA) for frame in guide])
        vectors[spec.id] = down.astype(np.int16)
        rows[spec.id] = {"recipe": asdict(spec), "guides_only": True, "sample_frames": len(sample),
                         "changed_pixels_min": int(changed.sum(axis=(1, 2)).min()),
                         "pixels_at_10_percent_veil_min": int((amount > .10).sum(axis=(1, 2)).min())}
    edges = []
    for first, second in combinations(vectors, 2):
        rgb = np.abs(vectors[first] - vectors[second]).mean(axis=-1)
        # Operational guide-level rule: at least 5% of the measured far
        # strip differs by four or more RGB code values at most time points.
        strong = float(np.median(np.mean(rgb >= 4, axis=(1, 2))))
        edges.append((strong, first, second))
    nearest = {key: min(strong for strong, first, second in edges if key in (first, second)) for key in vectors}
    for key, value in nearest.items():
        rows[key]["minimum_pairwise_area_fraction"] = value
    linear_master = linear(source)
    views = {}
    for spec in [row for row in recipes() if row.id in chosen]:
        guide, amount = target(spec, source, linear_master, phase, horizon, far, lights)
        changed = np.any(guide != source, axis=-1)
        if np.any(changed & np.logical_or.reduce(list(guards.values()))):
            raise ValueError(f"{spec.id} touched protected areas while building its full guide.")
        qualifying_area = int((amount > .10).sum(axis=(1, 2)).min())
        save_guide(work / "guides" / spec.id, spec, guide, far, qualifying_area, guards, far_meta, fog_meta)
        views[spec.id] = guide[[0, 72, 134]]
    representative = {key: views[key] for key in PILOTS if key in views}
    if representative:
        contact_sheet(work / "fog-guide-comparison.jpg", source[[0, 72, 134]], representative)
    close = [(value, first, second) for value, first, second in sorted(edges) if value < .05]
    dump(work / "guide-audit.json", {
        "status": "guides_only", "candidate_recipes": len(rows), "full_motion_guides": list(views),
        "npu_calls": 0, "hypit_deliveries": 0,
        "source_sha256": FROZEN_MASTER[1], "original_h3_fog_reference": fog_meta, "wet_road_donor_audit": rain,
        "distinctness": {"frames": list(AUDIT_FRAMES), "compared_pairs": len(edges),
                         "pairs_passing": len(edges) - len(close), "absolute_rgb_difference_min": 4,
                         "minimum_area_fraction": .05, "worst_pairs": close[:40]},
        "orders": rows, "seconds": time.perf_counter() - start,
    })


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--work", type=Path, default=RUNTIME / "replacement-weather-batch")
    args.add_argument("--orders", nargs="+", choices=[row.id for row in recipes()], default=PILOTS)
    cli = args.parse_args()
    sample_run(cli.work.resolve(), cli.orders)

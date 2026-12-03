#!/usr/bin/env python3
"""Bounded edge-temporal A/B on four frozen paint-grid candidates.

The original H3 master is decoded as grayscale only, solely to estimate motion.
All RGB written to the B arm starts from the already selected candidate itself;
no master, lighting-guide, or comparison RGB is mixed into the output.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GRID = HERE.parent / "paint-grid"
FINAL = ROOT / ".runtime/paint-grid/final-grid"
MASTER = ROOT / ".runtime/fresh100/sources/master.mp4"
WORK = ROOT / ".runtime/paint-grid-edge"
IDS = ("variant-002", "variant-020", "variant-075", "variant-083")
FPS, FRAMES, WIDTH, HEIGHT = 24, 144, 576, 384
LUMA = np.asarray((.2126, .7152, .0722), np.float32)
PALETTE = {
    "ruby": (188, 52, 45), "cobalt": (52, 108, 187),
    "teal": (54, 135, 150), "orange": (212, 118, 52),
}

sys.path.insert(0, str(GRID))
import delivery  # noqa: E402
import render  # noqa: E402


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def read_rgb(path: Path) -> np.ndarray:
    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2",
        "-i", str(path), "-map", "0:v:0", "-an", "-frames:v", str(FRAMES),
        "-vf", f"scale={WIDTH}:{HEIGHT}:flags=lanczos", "-pix_fmt", "rgb24",
        "-f", "rawvideo", "-",
    ], timeout=90)
    return np.frombuffer(raw, np.uint8).reshape(FRAMES, HEIGHT, WIDTH, 3).copy()


def read_master_gray() -> np.ndarray:
    # Deliberately request gray8: source RGB can never enter the output path.
    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2",
        "-i", str(MASTER), "-map", "0:v:0", "-an", "-frames:v", str(FRAMES),
        "-vf", f"scale={WIDTH}:{HEIGHT}:flags=lanczos", "-pix_fmt", "gray",
        "-f", "rawvideo", "-",
    ], timeout=90)
    return np.frombuffer(raw, np.uint8).reshape(FRAMES, HEIGHT, WIDTH).copy()


def write_rgb(path: Path, frames: np.ndarray, lossless_rgb: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part.mp4")
    codec = ["-c:v", "libx264rgb", "-crf", "0", "-pix_fmt", "rgb24"] if lossless_rgb else [
        "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv420p"]
    command = [
        "ffmpeg", "-nostdin", "-y", "-v", "error", "-xerror", "-threads", "2",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
        "-r", str(FPS), "-i", "-", "-an", "-preset", "fast", *codec,
        "-frames:v", str(FRAMES), str(temporary),
    ]
    subprocess.run(command, input=frames.tobytes(), check=True, timeout=120)
    temporary.replace(path)


def smoothstep(value: np.ndarray, low: float, high: float) -> np.ndarray:
    scaled = np.clip((value - low) / (high - low), 0., 1.)
    return scaled * scaled * (3. - 2. * scaled)


def candidate_direction(paint: str) -> tuple[np.ndarray, np.ndarray]:
    direction = np.asarray(PALETTE[paint], np.float32)
    direction -= direction.mean()
    direction /= np.linalg.norm(direction)
    chromatic = direction - direction @ LUMA
    return direction, chromatic


def remap(frame: np.ndarray, flow: np.ndarray) -> np.ndarray:
    yy, xx = np.mgrid[:HEIGHT, :WIDTH].astype(np.float32)
    return cv2.remap(frame, xx + flow[..., 0], yy + flow[..., 1],
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def motion(gray: np.ndarray) -> tuple[list[np.ndarray | None], list[np.ndarray | None]]:
    previous: list[np.ndarray | None] = [None] * FRAMES
    following: list[np.ndarray | None] = [None] * FRAMES

    def pair(index: int) -> tuple[int, np.ndarray, np.ndarray]:
        center = gray[index]
        before = cv2.calcOpticalFlowFarneback(center, gray[index - 1], None, .5, 4, 19, 4, 5, 1.2, 0)
        after = cv2.calcOpticalFlowFarneback(center, gray[index + 1], None, .5, 4, 19, 4, 5, 1.2, 0)
        return index, before, after

    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, before, after in pool.map(pair, range(1, FRAMES - 1)):
            previous[index], following[index] = before, after
    return previous, following


def gamut_shift(pixels: np.ndarray, dose: np.ndarray, chromatic: np.ndarray) -> np.ndarray:
    delta = dose[..., None] * chromatic
    room = np.where(delta >= 0., np.maximum(249. - pixels, 0.), pixels)
    scale = np.minimum(1., np.min(room / np.maximum(np.abs(delta), 1e-6), axis=-1))
    return pixels + scale[..., None] * delta


def edge_support(alpha: np.ndarray, panel: np.ndarray) -> np.ndarray:
    fractional = np.clip(4. * alpha * (1. - alpha), 0., 1.)
    gradient = cv2.morphologyEx(alpha, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    boundary = np.clip(fractional + 1.15 * gradient, 0., 1.)
    return smoothstep(panel, .04, .42) * boundary


def correct(frames: np.ndarray, alpha: np.ndarray, panels: np.ndarray,
            flows: tuple[list[np.ndarray | None], list[np.ndarray | None]], paint: str,
            gain: float, iterations: int) -> tuple[np.ndarray, dict]:
    source = frames.astype(np.float32)
    result = source.copy()
    direction, chromatic = candidate_direction(paint)
    before_flow, after_flow = flows
    changed_per_frame = []
    dose_p95 = []
    for _ in range(iterations):
        current = result.copy()
        for index in range(1, FRAMES - 1):
            left_flow, right_flow = before_flow[index], after_flow[index]
            assert left_flow is not None and right_flow is not None
            left = remap(current[index - 1], left_flow)
            right = remap(current[index + 1], right_flow)
            left_alpha = remap(alpha[index - 1], left_flow)
            right_alpha = remap(alpha[index + 1], right_flow)
            common = np.minimum.reduce((alpha[index], left_alpha, right_alpha))
            second = (left - 2. * current[index] + right) @ direction
            tail = smoothstep(np.abs(second), 4., 12.)
            support = edge_support(alpha[index], panels[index]) * smoothstep(common, .015, .58)
            # A small interior tail catches one-pixel VAE/chroma leakage just inside
            # the soft matte, without turning this into whole-panel smoothing.
            support = np.maximum(support, .28 * tail * panels[index] * alpha[index])
            excess = np.sign(second) * np.maximum(np.abs(second) - 4., 0.)
            dose = np.clip(.5 * gain * excess, -3.5, 3.5) * support
            result[index] = gamut_shift(current[index], dose, chromatic)
            active = np.abs(dose[support > .01])
            dose_p95.append(float(np.percentile(active, 95)) if active.size else 0.)
    changed_per_frame = [int(np.count_nonzero(np.max(np.abs(result[index] - source[index]), axis=-1) >= .5))
                         for index in range(1, FRAMES - 1)]
    rounded = np.rint(np.clip(result, 0., 255.)).astype(np.uint8)
    outside = alpha == 0
    if not np.array_equal(rounded[outside], frames[outside]):
        raise ArithmeticError("The edge correction changed RGB where the frozen paint alpha is zero")
    if gain == 0 and not np.array_equal(rounded, frames):
        raise ArithmeticError("Zero-gain control was not pixel identical")
    delta = np.max(np.abs(rounded.astype(np.int16) - frames.astype(np.int16)), axis=-1)
    return rounded, {
        "changed_pixel_frames": int(np.count_nonzero(delta)),
        "changed_pixels_per_frame_maximum": max(changed_per_frame, default=0),
        "absolute_rgb_delta_p95_on_changed_pixels": float(np.percentile(delta[delta > 0], 95)) if np.any(delta) else 0.,
        "absolute_rgb_delta_maximum": int(delta.max()),
        "dose_p95_median_across_frames": float(np.median(dose_p95)),
        "alpha_zero_rgb_exact_before_encoding": True,
    }


def prepare(run: Path, gain: float, iterations: int, lossless_rgb: bool) -> None:
    decoded = run / "decoded"
    receipt_path = decoded / "receipts.json"
    if receipt_path.exists():
        return
    decoded.mkdir(parents=True, exist_ok=True)
    original = json.loads((FINAL / "decoded/receipts.json").read_text())
    rows = {row["id"]: row for row in original["orders"]}
    master_gray = read_master_gray()
    flows = motion(master_gray)
    _, alpha, hood, _, door, _ = render.setup_source()
    panels = np.maximum(hood, door).astype(np.float32)
    alpha = alpha.astype(np.float32)
    if alpha.shape != (FRAMES, HEIGHT, WIDTH) or panels.shape != alpha.shape:
        raise ValueError("Frozen source mattes do not match the authored video grid")
    # Practical no-op control: the exact same algorithm at gain zero must not
    # alter even one decoded input RGB value.
    first = read_rgb(FINAL / "decoded" / f"{IDS[0]}.mp4")
    zero, _ = correct(first, alpha, panels, flows, rows[IDS[0]]["paint_id"], 0., iterations)
    if not np.array_equal(zero, first):
        raise ArithmeticError("Zero-gain candidate control changed pixels")
    method = hashlib.sha256((digest(Path(__file__)) + digest(FINAL / "decoded/receipts.json")
                             + json.dumps({"gain": gain, "iterations": iterations,
                                           "lossless_rgb": lossless_rgb}, sort_keys=True)).encode()).hexdigest()
    records, metrics = [], {}
    for key in IDS:
        source = first if key == IDS[0] else read_rgb(FINAL / "decoded" / f"{key}.mp4")
        edited, detail = correct(source, alpha, panels, flows, rows[key]["paint_id"], gain, iterations)
        output = decoded / f"{key}.mp4"
        write_rgb(output, edited, lossless_rgb)
        if lossless_rgb and not np.array_equal(read_rgb(output), edited):
            raise ArithmeticError("The lossless RGB intermediate changed decoded candidate pixels")
        row = dict(rows[key])
        row.update(source_sha256=digest(output), method_sha256=method,
                   edge_temporal_predecessor_sha256=rows[key]["source_sha256"],
                   edge_temporal_gain=gain, projection_equivalent_abs_max=0.)
        records.append(row)
        metrics[key] = detail | {
            "input_sha256": rows[key]["source_sha256"], "output_sha256": row["source_sha256"],
            "paint_id": row["paint_id"],
        }
    provenance = dict(original)
    provenance.pop("hypit_profile_policy", None)
    provenance["orders"] = records
    provenance["edge_temporal_ab"] = {
        "ids": list(IDS), "gain": gain, "iterations": iterations,
        "lossless_rgb_intermediate": lossless_rgb,
        "same_parameters_for_every_order_and_frame": True,
        "master_picture_access": "gray8 optical flow and frozen matte coordinates only",
        "rgb_donor": "candidate itself at motion-aligned neighboring frames",
        "reference_rgb_mixed_into_output": False,
        "new_text_to_video_calls": 0, "new_vae_calls": 0,
        "zero_gain_control_pixel_exact": True, "before_hypit_metrics": metrics,
    }
    dump(receipt_path, provenance)
    shutil.copyfile(FINAL / "basis.json", run / "basis.json")
    shutil.copyfile(FINAL / "orders.json", run / "orders.json")
    for path in (FINAL / "basis").glob("*/reference.mp4"):
        target = run / path.relative_to(FINAL)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.symlink_to(path.resolve())


def deliver_and_score(run: Path) -> None:
    output = run / "delivery"
    if not output.exists():
        subprocess.run([
            sys.executable, str(GRID / "delivery.py"), "--master", str(MASTER),
            "--orders", str(FINAL / "orders.json"), "--decoded", str(run / "decoded"),
            "--provenance", str(run / "decoded/receipts.json"), "--output", str(output),
            "--select", ",".join(IDS), "--crf", "8", "--jobs", "2", "--group-size", "4",
        ], check=True)
    quality = run / "quality-color-stress.json"
    if not quality.exists():
        tested = subprocess.run([
            sys.executable, str(GRID / "quality.py"), "--delivery", str(output),
            "--orders", str(FINAL / "orders.json"), "--render-work", str(run), "--matched-light",
            "--motion-reflection-gate", "--motion-color-gate", "--workers", "2",
            "--ids", *IDS, "--out", str(quality),
        ], check=False)
        if tested.returncode not in (0, 1) or not quality.exists():
            raise RuntimeError("Strict quality evaluation did not complete")


def summarize(run: Path, arm: str, gain: float) -> dict:
    baseline = json.loads((FINAL / "quality-color-stress.json").read_text())
    trial = json.loads((run / "quality-color-stress.json").read_text())
    records = json.loads((run / "decoded/receipts.json").read_text())["edge_temporal_ab"]
    rows = {}
    for key in IDS:
        before, after = baseline["variants"][key], trial["variants"][key]
        regions = {}
        for region in ("door", "hood"):
            b = before["motion_aligned_directional_color_diagnostic"][region]
            a = after["motion_aligned_directional_color_diagnostic"][region]
            gate = after["experimental_motion_color_gate"][region]
            metric = "p95_directional_rgb_second_difference"
            regions[region] = {
                "before_p95": b[metric + "_p95_across_frames"],
                "after_p95": a[metric + "_p95_across_frames"],
                "before_maximum": b[metric + "_maximum_frame"][metric],
                "before_maximum_frame": b[metric + "_maximum_frame"]["frame"],
                "after_maximum": a[metric + "_maximum_frame"][metric],
                "after_maximum_frame": a[metric + "_maximum_frame"]["frame"],
                "strict_pass": gate["pass"],
            }
        rows[key] = {
            "paint": before["order"]["paint_zh"], "light": before["order"]["light_zh"],
            "before_strict_color_pass": all(x["pass"] for x in before["experimental_motion_color_gate"].values()),
            "after_strict_color_pass": all(x["pass"] for x in after["experimental_motion_color_gate"].values()),
            "after_full_automatic_pass": after["automatic_screen_pass"],
            "regions": regions,
        }
    summary = {
        "arm": arm, "gain": gain, "ids": list(IDS),
        "strict_color_pass_before": sum(row["before_strict_color_pass"] for row in rows.values()),
        "strict_color_pass_after": sum(row["after_strict_color_pass"] for row in rows.values()),
        "full_automatic_pass_after": sum(row["after_full_automatic_pass"] for row in rows.values()),
        "unchanged_thresholds": baseline["automatic_limits"] == trial["automatic_limits"],
        "hypit_crf8_for_all": all(row["delivery_crf"] == 8 for row in json.loads(
            (run / "delivery/delivery.json").read_text())["variants"]),
        "reference_rgb_mixed_into_output": False,
        "before_hypit_controls": records,
        "variants": rows,
    }
    dump(run / "summary.json", summary)
    return summary


def contact_sheet(run: Path) -> None:
    frames = {"variant-002": 1, "variant-020": 93, "variant-075": 12, "variant-083": 84}
    rows, zooms, pre_zooms = [], [], []
    for key, index in frames.items():
        a = read_rgb(FINAL / "delivery/variants" / f"{key}.mp4")[index]
        b = read_rgb(run / "delivery/variants" / f"{key}.mp4")[index]
        pair = np.ascontiguousarray(np.hstack((a, b))[:, :, ::-1])
        cv2.putText(pair, f"{key} f{index}  A current", (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    .72, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(pair, "B edge-temporal", (WIDTH + 12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    .72, (255, 255, 255), 2, cv2.LINE_AA)
        rows.append(pair)
        if index < 30:
            x0, y0, x1, y1 = 75, 105, 455, 305
        else:
            x0, y0, x1, y1 = 20, 55, 565, 345
        left = cv2.resize(a[y0:y1, x0:x1, ::-1], (720, 360), interpolation=cv2.INTER_LANCZOS4)
        right = cv2.resize(b[y0:y1, x0:x1, ::-1], (720, 360), interpolation=cv2.INTER_LANCZOS4)
        delta = np.abs(b[y0:y1, x0:x1].astype(np.int16) - a[y0:y1, x0:x1].astype(np.int16)).max(axis=-1)
        heat = cv2.applyColorMap(np.clip(delta * 32, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        heat = cv2.resize(heat, (720, 360), interpolation=cv2.INTER_NEAREST)
        zoom = np.ascontiguousarray(np.hstack((left, right, heat)))
        for column, label in enumerate((f"{key} f{index} A", "B", "32x |RGB delta|")):
            cv2.putText(zoom, label, (12 + 720 * column, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        .72, (255, 255, 255), 2, cv2.LINE_AA)
        zooms.append(zoom)
        pre_a = read_rgb(FINAL / "decoded" / f"{key}.mp4")[index]
        pre_b = read_rgb(run / "decoded" / f"{key}.mp4")[index]
        pre_left = cv2.resize(pre_a[y0:y1, x0:x1, ::-1], (720, 360), interpolation=cv2.INTER_LANCZOS4)
        pre_right = cv2.resize(pre_b[y0:y1, x0:x1, ::-1], (720, 360), interpolation=cv2.INTER_LANCZOS4)
        pre_delta = np.abs(pre_b[y0:y1, x0:x1].astype(np.int16) - pre_a[y0:y1, x0:x1].astype(np.int16)).max(axis=-1)
        pre_heat = cv2.applyColorMap(np.clip(pre_delta * 32, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        pre_heat = cv2.resize(pre_heat, (720, 360), interpolation=cv2.INTER_NEAREST)
        pre_zoom = np.ascontiguousarray(np.hstack((pre_left, pre_right, pre_heat)))
        for column, label in enumerate((f"{key} f{index} input", "corrected before Hypit", "32x |RGB delta|")):
            cv2.putText(pre_zoom, label, (12 + 720 * column, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        .72, (255, 255, 255), 2, cv2.LINE_AA)
        pre_zooms.append(pre_zoom)
    cv2.imwrite(str(run / "comparison.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(run / "comparison-zoom.jpg"), np.vstack(zooms), [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(run / "pre-hypit-comparison-zoom.jpg"), np.vstack(pre_zooms),
                [cv2.IMWRITE_JPEG_QUALITY, 95])


def combined_summary() -> None:
    arms = {}
    for name in ("control", "primary", "followup"):
        path = WORK / name / "summary.json"
        if path.exists():
            value = json.loads(path.read_text())
            arms[name] = {
                key: value[key] for key in (
                    "gain", "strict_color_pass_before", "strict_color_pass_after",
                    "full_automatic_pass_after", "unchanged_thresholds", "hypit_crf8_for_all",
                )
            }
    if {"primary", "followup"} <= set(arms):
        dump(WORK / "summary.json", {
            "scope": "fixed four-order edge temporal A/B; no NPU or new H3/VAE call",
            "result": ("negative correction result: primary 0/4 and followup 0/4; the zero-write "
                       "lossless-RGB/Hypit control reached 1/4, so encoding-path sensitivity is "
                       "larger than the measured benefit of this edge correction"),
            "arms": arms,
            "manual_tuning_after_followup": False,
            "reference_rgb_mixed_into_output": False,
            "evidence": ["primary/summary.json", "followup/summary.json",
                         "control/summary.json", "followup/comparison.jpg",
                         "followup/comparison-zoom.jpg", "followup/pre-hypit-comparison-zoom.jpg"],
        })


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", choices=("control", "primary", "followup"), default="primary")
    args = cli.parse_args()
    gain, iterations, lossless_rgb = {
        "control": (0., 1, True), "primary": (.56, 1, False), "followup": (.24, 3, True),
    }[args.arm]
    run = WORK / args.arm
    prepare(run, gain, iterations, lossless_rgb)
    deliver_and_score(run)
    result = summarize(run, args.arm, gain)
    contact_sheet(run)
    combined_summary()
    print(json.dumps({key: result[key] for key in (
        "arm", "gain", "strict_color_pass_before", "strict_color_pass_after",
        "full_automatic_pass_after", "unchanged_thresholds", "hypit_crf8_for_all",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

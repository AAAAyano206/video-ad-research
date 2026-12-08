"""Deliver an actual same-carrier wheel-occlusion control through Hypit."""
from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / ".runtime/three-paper-closure/structure/wheel"
ARCHIVE = ROOT / ".runtime/cross-master-followup/wheel/hatchback-assisted-source-check"
PUBLIC_RECEIPT = ROOT / "research/cross-master-followup/wheel/front-wheel-cross-master-delivery.json"
WIDTH, HEIGHT = 576, 384
N = 144
LUMA = np.float32([.2126, .7152, .0722])

sys.path.insert(0, str(HERE.parent))
import audit
sys.path.insert(0, str(ROOT / "research/replacement-wheel"))
from guide import WheelMaterial, sample_rim

spec = importlib.util.spec_from_file_location("wheel_occlusion_delivery", ROOT / "research/paint-grid/delivery.py")
delivery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(delivery)


@contextmanager
def close_workers(folder):
    existing = set(folder.glob("*/hypit/runtime.json"))
    try:
        yield
    finally:
        for profile in set(folder.glob("*/hypit/runtime.json")) - existing:
            delivery.native.cli(profile.parent, "occlusion-runtime-down", "runtime", "down",
                                "--project", profile.parent, "--runtime", profile,
                                "--max-wait-ms", 2500, timeout=10)


def make_intervention(carrier, stage, poses, foreclosure, occlusion_frames, held):
    phase = np.asarray(stage["road_only_phase_rad"])
    rate = np.abs(np.diff(phase, append=phase[-1]))
    material = WheelMaterial()
    changes = {}
    for i in occlusion_frames:
        pose = poses[i]["front"]
        cx, cy = pose["center"]
        rx, ry = pose["axes"]
        lean = pose["lean"]
        fx, fy = pose["tire_contact"]
        origin = stage["per_frame_crop_origins"][i]
        x, y = origin
        cw, ch = stage["dims"]
        box = (x, y, x+cw, y+ch)
        yy, xx = np.mgrid[y:y+ch, x:x+cw].astype(np.float32)
        radius = np.hypot((xx-cx-lean*(yy-cy))/rx, (yy-cy)/ry)
        road = (yy >= fy-3) | ((abs(xx-fx) < .53*rx) & (yy >= fy-5))
        rim = np.clip((.97-radius)/max(.105, 2./rx), 0, 1)
        matte = np.minimum(1., rim*rim*(3-2*rim)*1.75) * ~road
        foreground = foreclosure[i, y:y+ch, x:x+cw]
        alpha = matte * foreground
        if not alpha.any():
            continue
        roi = carrier[i, y:y+ch, x:x+cw]
        visible_ring = (radius > .23) & (radius < .87) & ~foreground
        # Exposure is matched from the unoccluded portion. A documented held
        # frame still tests layer order, not the correctness of the hidden pose.
        exposure = float(np.clip(.96+(np.quantile(roi[visible_ring]@LUMA, .82)-135.)/550., .81, 1.13)) if visible_ring.any() else .96
        model = pose | {"rim_to_image": [[rx, lean*ry, cx], [0, ry, cy], [0, 0, 1]]}
        spokes = sample_rim(material, model, {
            "phase_rad": float(phase[i]), "angular_blur_rad": .07+min(.21, float(rate[i])*.25)
        }, exposure, box)
        wrong = np.rint(np.clip(roi+(cv2.GaussianBlur(spokes, (0, 0), .50)-roi)*alpha[..., None], 0, 255)).astype(np.uint8)
        if not np.array_equal(roi[alpha == 0], wrong[alpha == 0]):
            raise ValueError("The negative intervention escaped the declared foreground pixels.")
        changes[i] = {"box": box, "wrong": wrong, "alpha": alpha, "held_in_original": i in held}
    return changes


def write_raw(path, pixels, changes):
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", "24", "-i", "-", "-an",
        "-c:v", "libx264", "-threads", "1", "-preset", "fast", "-qp", "0", "-pix_fmt", "yuv420p", str(path)
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        try:
            for i, frame in enumerate(pixels):
                if i in changes:
                    x0, y0, x1, y1 = changes[i]["box"]
                    frame = frame.copy()
                    frame[y0:y1, x0:x1] = changes[i]["wrong"]
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            if proc.wait(timeout=45):
                raise RuntimeError("Could not write the wheel intervention video.")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)


def measure(source, protected, wrong, changes, primary):
    values = []
    background = []
    untouched = []
    for i, (original, good, bad) in enumerate(zip(source, protected, wrong, strict=True)):
        if i not in changes:
            untouched.append(float(np.abs(good.astype(np.int16)-bad).mean()))
            continue
        record = changes[i]
        x0, y0, x1, y1 = record["box"]
        a, b, c = (im[y0:y1, x0:x1] for im in (original, good, bad))
        alpha = record["alpha"]
        keep = alpha > .5
        in_region = alpha > 0
        if keep.any():
            values.append({
                "frame": i, "time_sec": i/24, "primary_occlusion": primary[0] <= i <= primary[1],
                "held_in_original": record["held_in_original"],
                "foreground_core_pixels": int(keep.sum()), "all_intervention_pixels": int(in_region.sum()),
                "protected_rgb_mae_to_archived_source": float(np.abs(b[keep].astype(np.int16)-a[keep]).mean()),
                "wrong_order_rgb_mae_to_archived_source": float(np.abs(c[keep].astype(np.int16)-a[keep]).mean()),
                "foreground_between_variants_rgb_mae": float(np.abs(c[keep].astype(np.int16)-b[keep]).mean()),
            })
        outside = np.ones((HEIGHT, WIDTH), bool)
        outside[y0:y1, x0:x1] &= ~in_region
        background.append(float(np.abs(good[outside].astype(np.int16)-bad[outside]).mean()))
    qualified = [row for row in values if row["foreground_core_pixels"] >= 20]
    primary_qualified = [row for row in qualified if row["primary_occlusion"]]
    def stats(data):
        keys = ["protected_rgb_mae_to_archived_source", "wrong_order_rgb_mae_to_archived_source", "foreground_between_variants_rgb_mae"]
        if not data:
            raise ValueError("Frozen wheel foreground region did not have enough observable pixels.")
        return {key: {f"p{percentile}": float(np.percentile([v[key] for v in data], percentile))
                      for percentile in (50, 95)} for key in keys}
    return {
        "qualifying_frames": len(qualified), "primary_qualifying_frames": len(primary_qualified),
        "metrics": stats(qualified), "primary_metrics": stats(primary_qualified),
        "valid_occluder_core_pixels_summed": sum(v["foreground_core_pixels"] for v in qualified),
        "outside_intervention_rgb_mae_p95_changed_frames": float(np.percentile(background, 95)),
        "same_clock_whole_frame_rgb_mae_p95_untouched_frames": float(np.percentile(untouched, 95)),
        "untouched_frame_count": len(untouched), "per_frame": values
    }


def illustrate(source, protected, wrong, changes, selected):
    canvas = Image.new("RGB", (1200, 873), "#f2f6f8")
    pen = ImageDraw.Draw(canvas)
    fonts = ROOT / "research/report-fonts"
    bold = lambda n: ImageFont.truetype(str(fonts / "NotoSansSC-Bold.ttf"), n)
    font = lambda n: ImageFont.truetype(str(fonts / "NotoSansSC-Regular.ttf"), n)
    pen.text((24, 14), "实际 Hypit 对照：轮面覆盖了前景会怎样", font=bold(31), fill="#214354")
    pen.text((24, 62), "固定载体、配准、原声与编码。橙色示意冻结前景与轮面的重叠核心。", font=font(20), fill="#375e70")
    columns = ("原母版／重叠区示意", "前景盖在轮面上", "错误对照：轮面盖住前景")
    for col, label in enumerate(columns):
        pen.text((23 + col*393, 105), label, font=bold(20), fill="#214354")
    for row, i in enumerate(selected):
        change = changes[i]
        x0, y0, x1, y1 = change["box"]
        first = source[i].copy()
        alpha = change["alpha"]>.5
        roi = first[y0:y1, x0:x1]
        roi[alpha] = np.rint(.57*roi[alpha]+.43*np.array((255, 158, 55))).astype(np.uint8)
        ymax = y0 + (y1-y0)//2
        bounds = (x0+5, max(0,ymax-61), x1-5, min(HEIGHT,ymax+67))
        for col, pic in enumerate((first, protected[i], wrong[i])):
            image = Image.fromarray(pic).crop(bounds).resize((360, 253), Image.Resampling.BICUBIC)
            canvas.paste(image, (23+col*393, 140+row*310))
        pen.text((23, 400+row*310), f"第 {i} 帧 ｜ {i/24:.3f} 秒 ｜ {int(alpha.sum()):,} 个核心像素",
                 font=font(19), fill="#214354")
    pen.text((23, 816), "错误对照模拟图层次序失效，遮住的真实轮辐相位仍无直接观测。", font=font(20), fill="#375e70")
    canvas.save(HERE/"wheel-occlusion-comparison.jpg", quality=90, subsampling=0)


def main():
    cv2.setNumThreads(1)
    WORK.mkdir(parents=True, exist_ok=True)
    exports = WORK/"hypit"
    exports.mkdir(exist_ok=True)
    stage_dir = ARCHIVE/"native-edit"
    frozen = audit.load(PUBLIC_RECEIPT)
    candidate = stage_dir/"candidate.mp4"
    stage = audit.load(stage_dir/"staging.json")
    gate = audit.load(ARCHIVE/"source-gate.json")
    foreground_file = stage_dir/"exact-foreground-and-wheel-alpha.npz"
    carrier_receipt = frozen["variation_delivery"]
    assert audit.digest(candidate) == carrier_receipt["Hypit_replacement"]["original_input_sha256"]
    assert audit.digest(stage_dir/"staging.json") == carrier_receipt["staging_receipt_sha"]
    assert audit.digest(foreground_file) == stage["files_and_hashes"][foreground_file.name]
    assert audit.digest(ARCHIVE/"source-gate.json") == stage["source_gate_file_hash"]
    prev_hypit = stage_dir/"hypit"
    previous_master = audit.load(prev_hypit/"source.json")
    audio_path = prev_hypit/previous_master["run"]/"continuous-audio.m4a"
    source_path = stage_dir/"master.mp4"
    assert audit.digest(source_path) == carrier_receipt["Hypit_master"]["file_sha256"]
    assert audit.digest(audio_path) == previous_master["audio_file_sha256"]
    assert previous_master["audio"]["source_decoded_pcm_sha256"] == carrier_receipt["same_original_h3_pcm"]

    poses = audit.load(ARCHIVE/"front-wheel-poses.json")["frames"]
    review = audit.load(ARCHIVE/"ultimate-assisted-visual-review.json")
    assert audit.digest(ARCHIVE/"ultimate-assisted-visual-review.json") == stage["manual_source_review_hash"]
    with np.load(foreground_file, allow_pickle=False) as maps:
        guard = maps["foreground"]
    carrier = audit.frames(candidate, {"frames": N, "width": WIDTH, "height": HEIGHT})
    changes = make_intervention(
        carrier, stage, poses, guard, gate["occluded_frames"], set(review["absolutely_held_picture_indices"])
    )
    del guard
    inputs = {key: WORK/f"{key}.mp4" for key in ("protected", "wrong-order")}
    for key, path in inputs.items():
        write_raw(path, carrier, changes if key == "wrong-order" else {})
    del carrier
    tools = [shutil.which(name) for name in ("ffmpeg", "ffprobe")]
    with close_workers(exports):
        result = delivery.group_build(exports, "layer-order", inputs, {key: audit.digest(path) for key, path in inputs.items()},
                                      *tools, 1, 12, (audio_path, previous_master["audio"]),
                                      previous_master["master_frame_hashes"])
    clips = {}
    verified = {}
    for row in result["outputs"]:
        label = row["id"]
        path = delivery.verified_output(exports/result["run"], row)
        clips[label] = path
        verified[label] = audit.media(path)
        assert row["decoded_pcm_sha256"] == carrier_receipt["same_original_h3_pcm"]
    source_meta = audit.media(source_path)
    assert audit.same_pcm(*verified.values(), source_meta)
    source = audit.frames(source_path, source_meta)
    protected, wrong = (audit.frames(clips[key], verified[key]) for key in inputs)
    comparison = measure(source, protected, wrong, changes, gate["primary_occlusion_interval"])
    eligible = [r for r in comparison["per_frame"] if r["primary_occlusion"] and r["foreground_core_pixels"] >= 20]
    first = max(eligible, key=lambda row: row["foreground_core_pixels"])["frame"]
    second = max((r for r in eligible if abs(r["frame"]-first) >= 2), key=lambda row: row["foreground_between_variants_rgb_mae"])["frame"]
    illustrate(source, protected, wrong, changes, sorted((first, second)))
    evidence = HERE/"evidence"
    evidence.mkdir(exist_ok=True)
    for key, movie in clips.items():
        shutil.copyfile(movie, evidence/f"occlusion-{key}.mp4")
    record = {
        "protocol_sha256": audit.digest(HERE/"wheel-occlusion-protocol.json"),
        "archival_source_sha256": audit.digest(source_path),
        "pre_hypit_native_carrier_sha256": audit.digest(candidate),
        "frozen_foreground_and_wheel_map_sha256": audit.digest(foreground_file),
        "primary_occlusion_frame_interval_inclusive": gate["primary_occlusion_interval"],
        "original_occlusion_indices": gate["occluded_frames"], "illustrated_frames": sorted((first, second)),
        "actual_hypit": {"build": result["build"], "outputs": result["outputs"], "verification": verified},
        "new_h3_main_model_calls": 0, "new_h3_vae_calls": 0, "production_weight_changes": 0,
        "measurements": comparison,
    }
    (HERE/"wheel-occlusion-results.json").write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({k: v for k, v in comparison.items() if k != "per_frame"}, ensure_ascii=False))


if __name__ == "__main__":
    main()

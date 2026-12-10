"""Benchmark paint editing for a generated H3 archive and an unaccompanied camera MP4."""
from __future__ import annotations

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / ".runtime/dual-intake"
sys.path.insert(0, str(ROOT / "research/transfer-validation/paint"))
import forest
import delivery

spec = spec_from_file_location("paint_recheck", ROOT / "research/followup-papers/recheck-paint/run.py")
paint = module_from_spec(spec)
spec.loader.exec_module(paint)

CASES = ("generated", "external")
START = {"generated": 0, "external": 12}
MASTER = {
    "generated": ROOT / ".runtime/fresh100/sources/master.mp4",
    "external": ROOT / ".runtime/cross-master-followup/wheel/stock/pexels-7727415.mp4",
}
FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
FPS = 24
FRAMES = 144
WIDTH, HEIGHT = 384, 256
PROBE_W, PROBE_H = 192, 128
CHIP = [148, 84, 50]
CONFIG = paint.load(paint.PROTOCOL)
RECIPE = CONFIG["recipe"]
PROBE_FRAMES = RECIPE["vae_input_frames"]
forest.CPU_W, forest.CPU_H, forest.COUNT = PROBE_W, PROBE_H, PROBE_FRAMES
forest.UPPER, forest.CROP_H = 0, HEIGHT
cv2.setNumThreads(2)


def elapsed(start):
    return round(time.perf_counter() - start, 3)


def call(*args, data=None, timeout=180):
    return subprocess.run([str(a) for a in args], input=data, capture_output=True,
                          check=True, timeout=timeout).stdout


def media_filter(case, width, height):
    if case == "generated":
        return f"fps=24,scale={width}:{height}"
    return f"fps=24,scale={width}:{width * 9 // 16},pad={width}:{height}:0:(oh-ih)/2"


def make_probe(case):
    work = WORK / case
    work.mkdir(parents=True, exist_ok=True)
    path = work / "neutral.mp4"
    start = time.perf_counter()
    call(FFMPEG, "-nostdin", "-v", "error", "-y", "-ss", START[case], "-i", MASTER[case],
         "-an", "-vf", media_filter(case, PROBE_W, PROBE_H)
         + ",trim=end_frame=144,tpad=stop=14:stop_mode=clone", "-frames:v", PROBE_FRAMES,
         "-c:v", "libx264", "-qp", "0", "-threads", "2", "-pix_fmt", "yuv420p", path)
    return elapsed(start)


def cli_vision(case, vision):
    work = WORK / case
    pngs = work / "frames"
    pngs.mkdir(exist_ok=True)
    start = time.perf_counter()
    call(FFMPEG, "-nostdin", "-v", "error", "-y", "-i", work / "neutral.mp4",
         "-an", "-frames:v", FRAMES, "-threads", "2", pngs / "%03d.png")
    extraction = elapsed(start)
    start = time.perf_counter()
    call(vision, pngs, work / "vision", 4)
    return {"sample_frame_extraction_s": extraction, "vision_wall_s": elapsed(start)}


def generated_masks(path):
    cache = ROOT / ".runtime/fresh100/structure/structure-masks.npz"
    with np.load(cache, allow_pickle=False) as data:
        # The frozen optical guard protects wheels, glazing and lamps where it covers them.
        guard = data["vehicle_guard"] > 0
        paintable = (data["paint"] > 0) & ~guard
    assert paintable.shape == (FRAMES, HEIGHT, WIDTH)
    receipt = paint.load(ROOT / "research/fresh100/inputs/receipt-summary.json")["outputs"]["master"]
    full_receipt_path = ROOT / "research/fresh100/inputs/master-receipt.json"
    full_receipt = paint.load(full_receipt_path)
    forest.demand_hash(path, receipt["video_sha256"])
    plan = paint.load(ROOT / "research/fresh100/inputs/source-plan.json")
    if (plan["seed"] != receipt["seed"] or not plan["base_prompt"] or receipt["seconds"] != FRAMES / FPS
            or full_receipt["prompt_id"] != receipt["prompt_id"]):
        raise ValueError("Generation sidecar does not bind to the verified source.")
    return paintable, guard, {
        "source_mode": "archived original H3 job + independently prepared, source-matched paint mask",
        "mask_sha256": forest.digest(cache),
        "generation_receipt_sha256": forest.digest(full_receipt_path),
        "generation_seed": receipt["seed"],
        "generation_prompt_id": receipt["prompt_id"],
        "historical_generation_worker_s": receipt["remote_elapsed_seconds"],
        "historical_generation_submit_fetch_s": receipt["submit_poll_fetch_seconds"],
    }


def external_masks():
    path = HERE / "external-hood.json"
    data = paint.load(path)["keyframes"]
    keys = np.array([int(x) for x in data])
    vertices = np.array(list(data.values()), dtype=np.float32)
    distance_frame = np.arange(FRAMES)
    points = np.stack([np.interp(distance_frame, keys, column) for column in
                       vertices.reshape(len(keys), -1).T], axis=1).reshape(FRAMES, -1, 2)
    mattes = np.zeros((FRAMES, HEIGHT, WIDTH), np.uint8)
    for frame, contour in zip(mattes, points, strict=True):
        cv2.fillPoly(frame, [np.rint(contour * 2).astype(np.int32)], 1)
    # Evaluate all other local surfaces in a 12-pixel skirt around the hood.
    support = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    guard = np.stack([cv2.dilate(frame, support) > frame for frame in mattes])
    return mattes.astype(bool), guard, {
        "source_mode": "unaccompanied stock MP4; manual assisted hood boundaries from MP4 itself",
        "keyframes": keys.tolist(),
        "mask_annotation_sha256": forest.digest(path),
    }


def score_vision(case, paintable, guard):
    work = WORK / case / "vision"
    rows = paint.load(work / "vision.json")
    coverage, touched, iou, ids, other_paint = [], [], [], [], []
    for row in rows:
        if "mask" not in row:
            continue
        frame = row["frame"]
        w, h = row["mask"]
        labels = np.fromfile(work / f"{frame:03d}.mask", np.uint8).reshape(h, w)
        labels = cv2.resize(labels, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)
        target, protection = paintable[frame], guard[frame]
        counts = np.bincount(labels[target], minlength=2)
        ids.append(len(row["ids"]))
        # Give the coarse detector an oracle choice of instance using the reviewed paint.
        chosen = np.argmax(counts[1:]) + 1 if counts[1:].any() else -1
        detected = labels == chosen
        coverage.append(np.count_nonzero(detected & target) / max(1, np.count_nonzero(target)))
        touched.append(np.count_nonzero(detected & protection) / max(1, np.count_nonzero(protection)))
        iou.append(np.count_nonzero(detected & target) / max(1, np.count_nonzero(detected | target)))
        other_paint.append(np.count_nonzero((labels != 0) & ~detected))
    return {
        "mode": "oracle instance selection against reviewed paint; measures whole-object ceiling",
        "frames_sampled": len(rows),
        "frames_with_masks": len(coverage),
        "frames_with_multiple_foreground_instances": sum(i > 1 for i in ids),
        "median_other_foreground_pixels": float(np.median(other_paint)),
        "paint_recall_p50": round(float(np.median(coverage)), 5),
        "guard_pixels_in_vehicle_instance_p50": round(float(np.median(touched)), 5),
        "paint_iou_p50": round(float(np.median(iou)), 5),
    }


def score_single_seed_tracking(source):
    """Check whether a single hand-marked hood can be propagated without a model."""
    start = time.perf_counter()
    marks = paint.load(HERE / "external-hood.json")["keyframes"]
    frames = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in source]
    contour = np.asarray(marks["0"], dtype=np.float32) * 2
    tracks, failures = {0: contour.copy()}, 0
    for index, (prev, next_frame) in enumerate(zip(frames, frames[1:]), 1):
        scope = np.zeros_like(prev)
        cv2.fillPoly(scope, [np.rint(contour).astype(np.int32)], 255)
        region = cv2.dilate(scope, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
        points = cv2.goodFeaturesToTrack(prev, 50, .012, 4, mask=region)
        affine = None
        if points is not None and len(points) >= 4:
            advanced, status, _ = cv2.calcOpticalFlowPyrLK(prev, next_frame, points, None)
            matched = status.ravel() == 1
            if matched.sum() >= 4:
                affine, _ = cv2.estimateAffinePartial2D(points[matched], advanced[matched],
                                                         method=cv2.RANSAC, ransacReprojThreshold=2.)
        if affine is None:
            failures += 1
        else:
            contour = cv2.transform(contour[None], affine)[0]
        tracks[index] = contour.copy()
    overlap = {}
    for key, actual in list(marks.items())[1:]:
        pred, truth = np.zeros_like(frames[0]), np.zeros_like(frames[0])
        cv2.fillPoly(pred, [np.rint(tracks[int(key)]).astype(np.int32)], 1)
        cv2.fillPoly(truth, [np.asarray(actual, np.int32) * 2], 1)
        overlap[key] = round(float((pred & truth).sum() / (pred | truth).sum()), 5)
    return {"seconds": elapsed(start), "one_seed": True, "transform_failures": failures,
            "heldout_marked_frames": overlap, "median_iou": round(float(np.median(list(overlap.values()))), 5)}


def prepare(case, vision):
    work = WORK / case
    raw_path = MASTER[case]
    raw_digest = forest.digest(raw_path)
    start = time.perf_counter()
    normalized = work / "source.mp4"
    if case == "generated":
        shutil.copyfile(raw_path, normalized)
    else:
        call(FFMPEG, "-nostdin", "-v", "error", "-y", "-ss", START[case], "-i", raw_path,
             "-t", "6", "-map", "0:v:0", "-map", "0:a:0?",
             "-vf", media_filter(case, WIDTH, HEIGHT),
             "-c:v", "libx264", "-qp", "0", "-threads", "2", "-pix_fmt", "yuv420p",
             "-af", "asetpts=PTS-STARTPTS", "-c:a", "aac", "-ar", "48000", "-ac", "2", normalized)
    source = forest.read(normalized)
    clocks = {"source_hash_and_normalize_note": "video normalize and decode; hash excluded",
              "source_normalize_and_decode_s": elapsed(start)}
    start = time.perf_counter()
    paintable, guard, lineage = generated_masks(raw_path) if case == "generated" else external_masks()
    alpha = np.stack([forest.smooth(cv2.distanceTransform(frame.astype(np.uint8), cv2.DIST_L2, 5),
                                    1, RECIPE["matte_feather_px"]) for frame in paintable])
    clocks["reviewed_mask_load_or_interpolate_and_feather_s"] = elapsed(start)
    probe = {}
    if vision is not None:
        clocks.update(cli_vision(case, vision))
        probe = score_vision(case, paintable, guard)
    start = time.perf_counter()
    guide = paint.reference(source, alpha, CHIP, RECIPE)
    clocks["rgb_grade_s"] = elapsed(start)
    start = time.perf_counter()
    forest.cropped_input(work / "guide.mp4", guide)
    clocks["vae_guide_prepare_s"] = elapsed(start)
    (work / "mask.npz").unlink(missing_ok=True)
    np.savez_compressed(work / "mask.npz", alpha=alpha, guard=guard)
    np.save(work / "guide.npy", guide)
    clocks["probe_normalize_for_cold_receipt_s"] = json.loads((work / "probe-timing.json").read_text())
    annotation = [work / f"annotation-{key}" for key in ("start", "end")]
    if case == "external" and all(p.is_file() for p in annotation):
        clocks["assisted_keyframe_annotation_elapsed_s"] = int(annotation[1].read_text()) - int(annotation[0].read_text())
    record = {
        "case": case, "source_sha256": raw_digest,
        "normalized_source_sha256": forest.digest(normalized), "source_time_s": [START[case], START[case] + 6],
        "target_rgb": CHIP, "lens": "single moving shot", "lineage": lineage, "vision": probe, "wall_s": clocks,
        "paint_area_pixels_p50": int(np.median(paintable.sum(axis=(1, 2)))),
        "raw_source_streams": [{k: s[k] for k in ("codec_type", "codec_name", "width", "height",
                                  "avg_frame_rate", "sample_rate", "channels") if k in s}
                               for s in delivery.probe(FFPROBE, raw_path)["streams"]],
    }
    paint.save(work / "prepare.json", record)
    print(case, json.dumps({"wall_s": clocks, "vision": probe}, ensure_ascii=False), flush=True)


def job(work, name, operation, path):
    forest.OUT = work
    start = time.perf_counter()
    result, record = forest.cpu_job(name, operation, path)
    assert record["checkpoint_header_sha256"] == RECIPE["stock_matrix_header_sha256"]
    timing = work / name / "client-wall.json"
    if not timing.exists():
        if name == "neutral-encode":
            # Prestarted in its own logged client process before the mask was built.
            wall = None
        else:
            wall = elapsed(start)
        paint.save(timing, {"client_wall_s": wall})
    record.update(paint.load(timing))
    print(f"{work.name} {name}: {record['seconds']:.3f}s ModelArts; cache={record['cache_hit']}", flush=True)
    return result, record


def deliver(work, name, pics=None):
    phase = work / name
    start = time.perf_counter()
    phase.mkdir(exist_ok=True)
    path = work / "source.mp4"
    profiles, _ = forest.present.encoder(phase, 0)
    worker = Path(shutil.which("ffmpeg", path=profiles["PATH"]))
    project = phase / "hypit"
    delivery.write_project(project, str(worker), str(FFPROBE), 1)
    key = "source" if pics is None else "variant"
    if pics is not None:
        path = phase / "interchange.mp4"
        forest.write(path, pics)
    delivery.stage(project, key, path)
    ledger, result = delivery.build(project, name, [key], FPS, FRAMES)
    video = work / f"{name}.mp4"
    _, source_audio = delivery.layout(delivery.probe(FFPROBE, work / "source.mp4"))
    if source_audio is None:
        picture, built_audio = delivery.layout(delivery.probe(FFPROBE, result[key]))
        if (built_audio is not None or picture["codec_name"] != "h264"
                or (picture["width"], picture["height"]) != (WIDTH, HEIGHT)):
            raise ValueError("Unexpected video-only delivery format")
        frames = delivery.picture_frames(FFMPEG, result[key], FPS, FRAMES)
        shutil.copyfile(result[key], video)
        file = {"file_sha256": delivery.sha(video), "decoded_frames": len(frames),
                "decoded_pcm_sha256": None, "hypit_picture_archive_sha256": delivery.sha(result[key])}
        audio_record = {"audio_mode": "originally silent input preserved"}
    else:
        audio, audio_record = delivery.prepare_audio(FFMPEG, FFPROBE, phase, work / "source.mp4", FRAMES * 2000)
        file, _ = delivery.delivery_file(FFMPEG, FFPROBE, result[key], audio, video,
                                         WIDTH, HEIGHT, FPS, FRAMES, audio_record)
    return (ledger | file | {"wall_with_interchange_hypit_audio_and_checks_s": elapsed(start),
                            "timelocked_audio": audio_record}), video


def rgb(case):
    work = WORK / case
    imgs = np.load(work / "guide.npy", allow_pickle=False)
    original_ledger, _ = deliver(work, "baseline")
    rgb_ledger, _ = deliver(work, "rgb", imgs)
    paint.save(work / "rgb.json", {"baseline": original_ledger, "rgb": rgb_ledger})


def latent_step(case, stage):
    work = WORK / case
    if stage == "neutral-encode":
        result, record = job(work, stage, "encode", work / "neutral.mp4")
    elif stage == "guide-encode":
        result, record = job(work, "guide-encode", "encode", work / "guide.mp4")
    elif stage == "neutral-decode":
        result, record = job(work, "neutral-decode", "decode", work / "neutral-encode/code.latent")
    else:
        alpha = np.load(work / "mask.npz", allow_pickle=False)["alpha"]
        forest.OUT = work
        start = time.perf_counter()
        edited, rank_info = forest.fit_code(work / "neutral-encode/code.latent", work / "guide-encode/code.latent",
                                          forest.cut(alpha, pad=True))
        paint.save(work / "rank3.json", rank_info | {"local_fit_s": elapsed(start)})
        result, record = job(work, "edited-decode", "decode", edited)
    return result, record


def finish(case):
    work = WORK / case
    source = forest.read(work / "source.mp4")
    guide = np.load(work / "guide.npy", allow_pickle=False)
    with np.load(work / "mask.npz", allow_pickle=False) as archive:
        alpha, guard = archive["alpha"], archive["guard"]
    start = time.perf_counter()
    plain = forest.from_cpu(work / "neutral-decode/hero.mp4").astype(np.float32)
    edited = forest.from_cpu(work / "edited-decode/hero.mp4").astype(np.float32)
    pics = paint.finish(source, guide, alpha, edited - plain, RECIPE)
    finish_s = elapsed(start)
    ledger, _ = deliver(work, "latent", pics)
    deliveries = paint.load(work / "rgb.json") | {"latent": ledger}
    baseline = forest.read(work / "baseline.mp4")
    quality = {}
    for method, images in (("rgb", guide), ("latent", pics)):
        video = forest.read(work / f"{method}.mp4")
        stats, checks = paint.read_metrics(baseline, video, guide, alpha, guard, CONFIG)
        checks["unmodified_pixels_outside_matte"] = bool(np.array_equal(images[alpha == 0], source[alpha == 0]))
        checks["same_pcm"] = (deliveries[method]["decoded_pcm_sha256"] == deliveries["baseline"]["decoded_pcm_sha256"])
        quality[method] = {"stats": stats, "checks": checks, "passes": sum(checks.values()), "checks_total": len(checks)}
    names = ("neutral-encode", "guide-encode", "neutral-decode", "edited-decode")
    jobs = {name: paint.load(work / name / "receipt.json") for name in names}
    forest.demand_hash(work / "neutral.mp4", jobs["neutral-encode"]["input_sha256"])
    forest.demand_hash(work / "guide.mp4", jobs["guide-encode"]["input_sha256"])
    forest.demand_hash(work / "neutral-encode/code.latent", jobs["neutral-decode"]["input_sha256"])
    forest.demand_hash(work / "isolated-paint-rank3.latent", jobs["edited-decode"]["input_sha256"])
    for r in jobs.values():
        if not (r["resident_processes_unchanged"] and r["checkpoint_disk_identity_unchanged"]
                and not r["production_weight_written"] and r["worker_queue_submissions"] == 0):
            raise ValueError("Production protection guard failed.")
    preparation = paint.load(work / "prepare.json")
    if case == "generated":
        _, _, linked = generated_masks(MASTER[case])
        preparation["lineage"].update(linked)
    else:
        expected = paint.load(MASTER[case].with_suffix(".json"))["sha256"]
        if preparation["source_sha256"] != expected:
            raise ValueError("External source identity does not match the archived stock asset.")
    paint.save(work / "result.json", preparation | {
        "output": {"width": WIDTH, "height": HEIGHT, "fps": FPS, "frames": FRAMES, "seconds": FRAMES / FPS},
        "text_input_tokens_new": 0, "generative_h3_calls_new": 0,
        "vae_calls": {name: jobs[name] | (paint.load(work / name / "client-wall.json")
                      if (work / name / "client-wall.json").is_file() else {}) for name in names},
        "vae_cold_compute_wall_s": round(sum(r["seconds"] for r in jobs.values()), 3),
        "vae_warm_compute_wall_s": round(sum(jobs[k]["seconds"] for k in ("guide-encode", "edited-decode")), 3),
        "rank3": paint.load(work / "rank3.json"), "latent_finish_wall_s": finish_s,
        "delivery": deliveries, "quality": quality,
    })


def board():
    indices = (12, 72, 116, 141)
    width, height = 288, 184
    height_note = 46
    canvas = Image.new("RGB", (width * 4, (height + height_note) * len(indices) * 2 + 20), "#10171f")
    draw = ImageDraw.Draw(canvas)
    text = ImageFont.load_default(size=17)
    for k, case in enumerate(CASES):
        work = WORK / case
        videos = [forest.read(work / f"{name}.mp4") for name in ("baseline", "rgb", "latent")]
        alpha = np.load(work / "mask.npz", allow_pickle=False)["alpha"]
        for j, i in enumerate(indices):
            y = (k * len(indices) + j) * (height + height_note)
            draw.text((7, y + 4), f"{case.upper()} / {i/FPS:.2f} s", fill="white", font=text)
            overlay = videos[0][i].astype(np.float32)
            opacity = 0.54 * alpha[i, ..., None]
            overlay = (overlay * (1 - opacity) + np.array([30, 230, 128]) * opacity).astype(np.uint8)
            for a, (title, frame) in enumerate(zip(("Input", "Paint mask", "RGB + Hypit", "H3 VAE rank 3 + Hypit"),
                                                    (videos[0][i], overlay, videos[1][i], videos[2][i]), strict=True)):
                draw.text((a * width + 7, y + 24), title, fill="#afddff", font=text)
                canvas.paste(Image.fromarray(frame).resize((width, height)), (a * width, y + height_note))
    canvas.save(WORK / "same-frame.jpg", quality=92)


def detail_board():
    indices = (72, 141)
    rows = len(CASES) * len(indices)
    width, height = 388, 212
    spacing = 48
    canvas = Image.new("RGB", (width * 3, (height + spacing) * rows), "#111923")
    draw = ImageDraw.Draw(canvas)
    text = ImageFont.load_default(size=18)
    for k, case in enumerate(CASES):
        work = WORK / case
        frames = [forest.read(work / f"{arm}.mp4") for arm in ("baseline", "rgb", "latent")]
        alpha = np.load(work / "mask.npz", allow_pickle=False)["alpha"]
        for j, index in enumerate(indices):
            y = (k * len(indices) + j) * (height + spacing)
            ys, xs = np.nonzero(alpha[index] > .1)
            center_x, center_y = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
            half_w = int((xs.max() - xs.min()) / 2 + 28)
            half_h = int(half_w * height / width)
            bounds = (max(0, center_x - half_w), max(0, center_y - half_h),
                      min(WIDTH, center_x + half_w), min(HEIGHT, center_y + half_h))
            draw.text((8, y + 3), f"{case.upper()} / {index/FPS:.2f} s", fill="white", font=text)
            for a, (title, video) in enumerate(zip(("Input", "RGB + Hypit", "H3 VAE rank 3 + Hypit"),
                                                    frames, strict=True)):
                clip = Image.fromarray(video[index]).crop(bounds)
                clip.thumbnail((width, height), Image.Resampling.LANCZOS)
                if clip.width < width and clip.height < height:
                    scale = min(width / clip.width, height / clip.height)
                    clip = clip.resize((round(clip.width * scale), round(clip.height * scale)),
                                       Image.Resampling.LANCZOS)
                draw.text((a * width + 8, y + 24), title, fill="#afddff", font=text)
                canvas.paste(clip, (a * width + (width - clip.width) // 2, y + spacing))
    canvas.save(WORK / "same-frame-detail.jpg", quality=93)


def main():
    global WORK
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("probe", "prepare", "rgb", "neutral-encode", "guide-encode", "neutral-decode",
                                         "edited-decode", "finish", "board", "tracking"))
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--work", type=Path, default=WORK,
                        help="Use a fresh working directory to reproduce the experiment")
    parser.add_argument("--vision-binary", type=Path, default=ROOT / ".runtime/fresh100/structure/vision")
    parser.add_argument("--skip-vision", action="store_true", help="Run with reviewed masks only")
    args = parser.parse_args()
    WORK = args.work.resolve()
    if args.step == "board":
        board()
        detail_board()
        return
    if args.step == "tracking":
        work = WORK / "external"
        result = score_single_seed_tracking(forest.read(work / "source.mp4"))
        record = paint.load(work / "prepare.json")
        paint.save(work / "prepare.json", record | {"external_single_seed_optical_flow": result})
        print(json.dumps(result, ensure_ascii=False))
        return
    for case in (args.case,) if args.case else CASES:
        work = WORK / case
        if args.step == "probe":
            paint.save(work / "probe-timing.json", make_probe(case))
        elif args.step == "prepare":
            prepare(case, None if args.skip_vision else args.vision_binary)
        elif args.step == "rgb":
            rgb(case)
        elif args.step == "finish":
            finish(case)
        else:
            latent_step(case, args.step)


if __name__ == "__main__":
    main()

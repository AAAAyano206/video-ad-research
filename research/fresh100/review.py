"""Independently audit the fresh H3-derived candidates, without invoking a model."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
import hashlib
from itertools import combinations
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = (12, 36, 66, 102, 132)
DESCRIPTOR_SIZE = (48, 32)
MASTER_SHA256 = "8998bea8e1ef2fe29d63e5e7456c92a03e83f2d85520350dd56591026b980d7e"
PAINT_IDS = ("ruby", "cobalt", "jade", "bronze", "plum", "slate", "ivory", "teal", "orange", "rose")
LIGHT_IDS = ("neutral", "warm", "cool", "late", "bright", "soft", "amber", "marine", "violet", "clear")
DIRECT_IDS = ("direct-red", "direct-blue", "direct-green")
PILOT_IDS = ("variant-001", "variant-015", "variant-028", "variant-097")
# Pixel-only proxy regions frozen on the fresh 384×256 silver master. Boxes
# track its original movement and are scaled proportionally on larger exports.
ROIS = (
    {"paint": [(143, 137, 185, 146)], "glass": [(102, 119, 147, 129)], "wheel": [(106, 150, 114, 163)]},
    {"paint": [(144, 139, 203, 150)], "glass": [(97, 112, 150, 125)], "wheel": [(108, 151, 120, 178)]},
    {"paint": [(78, 129, 122, 149), (243, 131, 279, 148)], "glass": [(149, 75, 178, 94)], "wheel": [(157, 161, 172, 189)]},
    {"paint": [(82, 134, 135, 154), (280, 138, 315, 151)], "glass": [(144, 73, 184, 96)], "wheel": [(210, 163, 227, 194)]},
    {"paint": [(79, 133, 124, 151), (248, 146, 286, 157)], "glass": [(136, 107, 181, 122)], "wheel": [(189, 160, 202, 185)]},
)


@dataclass(frozen=True)
class Video:
    frames: tuple[str, ...]
    pictures: np.ndarray
    audio_sha256: str | None
    audio_samples_per_channel: int
    file_sha256: str
    stream: dict
    audio: dict


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def command(*args, timeout=55) -> bytes:
    return subprocess.run(
        [str(arg) for arg in args], check=True, capture_output=True, timeout=timeout
    ).stdout


def decode(path: Path, frame_indices: tuple[int, ...], *, audio=True) -> Video:
    streams = json.loads(command("ffprobe", "-v", "error", "-show_streams", "-of", "json", path))["streams"]
    videos = [stream for stream in streams if stream["codec_type"] == "video"]
    audio_streams = [stream for stream in streams if stream["codec_type"] == "audio"]
    if len(videos) != 1 or (audio and len(audio_streams) != 1):
        raise ValueError("Expected one video track and, for assembly, exactly one audio track")
    stream = videos[0]
    if tuple(sorted(set(frame_indices))) != frame_indices or frame_indices[0] < 0:
        raise ValueError("Expected ordered, unique, non-negative frame indices")
    ffmpeg = ("ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-xerror", "-threads", "2", "-i", path)
    output = command(
        *ffmpeg, "-map", "0:v:0", "-pix_fmt", "rgb24", "-fps_mode", "passthrough",
        "-f", "framehash", "-hash", "sha256", "-",
    ).decode()
    lines = output.splitlines()
    frame_rate = Fraction(stream["avg_frame_rate"])
    frame_time_base = next(line.split()[2] for line in lines if line.startswith("#tb 0:"))
    if Fraction(frame_time_base) != 1 / frame_rate:
        raise ValueError(f"Decoded time base {frame_time_base} differs from the file's frame rate")
    rows = [line.split(",") for line in lines if not line.startswith("#")]
    if [int(frame[2]) for frame in rows] != list(range(len(rows))):
        raise ValueError("Decoded frame timestamps are irregular or do not begin at zero")
    if frame_indices[-1] >= len(rows):
        raise ValueError("Frame samples exceed the decoded video")
    if "nb_frames" in stream and int(stream["nb_frames"]) != len(rows):
        raise ValueError("Declared and decoded frame counts differ")
    pick = "+".join(rf"eq(n\,{frame})" for frame in frame_indices)
    pixels = command(
        *ffmpeg, "-map", "0:v:0", "-an", "-vf", f"select={pick},scale=384:256:flags=area",
        "-pix_fmt", "rgb24", "-fps_mode", "passthrough", "-f", "rawvideo", "-",
    )
    pictures = np.frombuffer(pixels, dtype=np.uint8).reshape(len(frame_indices), 256, 384, 3)
    pcm = command(*ffmpeg, "-map", "0:a:0", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                  "-f", "s16le", "-") if audio else b""
    audio_stream = audio_streams[0] if audio else {}
    if audio and (not pcm or len(pcm) % 4):
        raise ValueError("Decoded audio is empty or has incomplete samples")
    samples = len(pcm) // 4
    return Video(
        tuple(row[-1].strip() for row in rows),
        pictures,
        hashlib.sha256(pcm).hexdigest() if audio else None,
        samples,
        file_hash(path),
        stream,
        audio_stream,
    )


def describe_video(video: Video) -> dict:
    fields = ("codec_name", "width", "height", "avg_frame_rate", "start_time", "duration")
    audio_fields = ("codec_name", "sample_rate", "channels", "start_time", "duration")
    return {
        "video": {key: video.stream.get(key) for key in fields},
        "audio": {key: video.audio.get(key) for key in audio_fields},
        "decoded_frames": len(video.frames),
        "decoded_pcm_samples_per_channel": video.audio_samples_per_channel,
        "decoded_pcm_sha256": video.audio_sha256,
        "file_sha256": video.file_sha256,
    }


def expected_clock(video: Video, *, audio: bool) -> bool:
    stream = video.stream
    picture_matches = (
        (stream["width"], stream["height"], stream["codec_name"]) == (384, 256, "h264")
        and Fraction(stream["avg_frame_rate"]) == 24 and len(video.frames) == 144
        and abs(float(stream.get("start_time", "nan"))) < 1e-6
        and abs(float(stream.get("duration", "nan")) - 6) < 1e-6
    )
    sound = video.audio
    return picture_matches and (not audio or (
        sound["channels"] == 2 and sound["codec_name"] == "aac"
        and abs(float(sound.get("start_time", "nan"))) < 1e-6
        and abs(float(sound.get("duration", "nan")) - 6) < 1e-6
        and video.audio_samples_per_channel >= 6 * 48000
    ))


def crop_pixels(picture, boxes):
    return np.concatenate([picture[y0:y1, x0:x1].reshape(-1, 3) for x0, y0, x1, y1 in boxes])


def rgb_mae(left, right):
    return round(float(np.abs(left.astype(np.float32) - right).mean()), 6)


def proxy_metrics(original, candidate):
    metrics = []
    for frame, reference, output, boxes in zip(SAMPLES, original, candidate, ROIS, strict=True):
        source_paint = crop_pixels(reference, boxes["paint"])
        result_paint = crop_pixels(output, boxes["paint"])
        med = np.median(result_paint, axis=0)
        metrics.append({
            "frame_in_middle_shot": frame,
            "paint_median_rgb": med.tolist(),
            "paint_signed_delta_rgb": (med - np.median(source_paint, axis=0)).tolist(),
            "paint_rgb_mae": rgb_mae(source_paint, result_paint),
            "glass_rgb_mae": rgb_mae(crop_pixels(reference, boxes["glass"]), crop_pixels(output, boxes["glass"])),
            "wheel_rgb_mae": rgb_mae(crop_pixels(reference, boxes["wheel"]), crop_pixels(output, boxes["wheel"])),
            "far_sky_rgb_mae": rgb_mae(reference[:45], output[:45]),
            "whole_rgb_mae": rgb_mae(reference, output),
        })
    return {
        "per_frame": metrics,
        "medians_across_frames": {
            key: round(float(np.median([row[key] for row in metrics])), 6)
            for key in metrics[0] if key.endswith("_mae")
        },
    }


def descriptor(pictures):
    # Area reduction suppresses codec noise; this remains a pixel-space
    # duplicate heuristic rather than an identity/color/scene classifier.
    return np.stack([
        np.asarray(Image.fromarray(picture).resize(DESCRIPTOR_SIZE, Image.Resampling.BOX))
        for picture in pictures
    ]).astype(np.float32)


def nearest(rows, threshold):
    neighbors = {key: (None, float("inf")) for key in rows}
    close = []
    for left, right in combinations(rows, 2):
        distance = rgb_mae(rows[left], rows[right])
        if distance < neighbors[left][1]:
            neighbors[left] = (right, distance)
        if distance < neighbors[right][1]:
            neighbors[right] = (left, distance)
        if distance <= threshold:
            close.append({"a": left, "b": right, "coarse_rgb_mae": distance})
    return ({
        key: {"id": peer, "coarse_rgb_mae": value} for key, (peer, value) in neighbors.items() if peer
    }, close)


def presentation_font(size, bold=False):
    candidates = (
        Path("/System/Library/Fonts/STHeiti Medium.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    )
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def make_catalog(pictures, descriptions, output):
    tile_width, tile_height = 238, 206
    cols = min(5, len(pictures))
    rows = (len(pictures) + cols - 1) // cols
    page = Image.new("RGB", (cols * tile_width + 20, rows * tile_height + 60), "#edf2f4")
    draw = ImageDraw.Draw(page)
    font = presentation_font(15)
    draw.text((12, 13), "潜空间批次｜同一车镜第 2.75 秒", fill="#153545", font=presentation_font(24, bold=True))
    for i, (key, samples) in enumerate(pictures.items()):
        x, y = 10 + i % cols * tile_width, 53 + i // cols * tile_height
        image = Image.fromarray(samples[2]).resize((230, 153), Image.Resampling.LANCZOS)
        page.paste(image, (x, y))
        draw.text((x + 1, y + 156), key, fill="#153545", font=presentation_font(17, bold=True))
        label = descriptions.get(key, "")
        draw.text((x + 1, y + 179), label[:21], fill="#315460", font=font)
    page.save(output, quality=90, optimize=True)


def make_comparison(rows, output):
    cell_width, cell_height, border_left = 212, 148, 172
    page = Image.new("RGB", (cell_width * len(SAMPLES) + border_left + 14, cell_height * len(rows) + 67), "#edf2f4")
    draw = ImageDraw.Draw(page)
    ink = "#153545"
    draw.text((12, 9), "同秒抽帧审查｜独立原 H3 对照只用于判读", fill=ink, font=presentation_font(23, bold=True))
    for column, frame in enumerate(SAMPLES):
        draw.text((border_left + cell_width * column + 3, 43), f"{frame / 24:.2f} s", fill=ink,
                  font=presentation_font(15))
    for row, (label, pictures) in enumerate(rows):
        y = 65 + row * cell_height
        draw.text((10, y + 57), label[:13], fill=ink, font=presentation_font(17, bold=True))
        for column, picture in enumerate(pictures):
            image = Image.fromarray(picture).resize((207, 138), Image.Resampling.LANCZOS)
            page.paste(image, (border_left + column * cell_width, y))
    page.save(output, quality=91, optimize=True)


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def subset_id(paint, light):
    return f"variant-{PAINT_IDS.index(paint) * len(LIGHT_IDS) + LIGHT_IDS.index(light) + 1:03d}"


def topology_fingerprint(pictures):
    # Five aligned grayscale gradient patches show whether detail at the
    # original driver's glass and wheel positions survives. Compare layout,
    # not absolute exposure, because lighting is an explicit edit axis.
    values = []
    for i, boxes in enumerate(ROIS):
        patches = {}
        for key in ("glass", "wheel"):
            x0, y0, x1, y1 = boxes[key][0]
            gray = pictures[i, y0:y1, x0:x1].astype(np.float32).mean(axis=2)
            patches[key] = np.concatenate((np.diff(gray, axis=0).ravel(), np.diff(gray, axis=1).ravel()))
        values.append(patches)
    return values


def cosine(left, right):
    norm = np.linalg.norm(left) * np.linalg.norm(right)
    return round(float(np.dot(left, right) / norm), 6) if norm > 1e-5 else None


def topology_similarity(reference, candidate):
    values = topology_fingerprint(candidate)
    return {key: [cosine(left[key], right[key]) for left, right in zip(reference, values, strict=True)]
            for key in ("glass", "wheel")}


def check_sources(work, master):
    base = Path(__file__).resolve().parent / "inputs"
    plan = read(base / "source-plan.json")
    original = read(base / "master-receipt.json")
    controls = {key: read(base / f"{key}-receipt.json") for key in DIRECT_IDS}
    expected_role = {"master": "only_new_master", **{key: "evaluation_only" for key in DIRECT_IDS}}
    for key, row in {"master": original, **controls}.items():
        if (row["role"] != expected_role[key] or plan["cases"][key]["role"] != expected_role[key]
                or row["graph_count"] != 1 or row["seed"] != plan["seed"]
                or not row["service_pids_unchanged"]
                or row["video_sha256"] != file_hash(work / "sources" / (key + ".mp4"))):
            raise ValueError(f"Original H3 source or comparison receipt mismatch: {key}")
    if (master.file_sha256 != MASTER_SHA256
            or len({row["prompt_id"] for row in (original, *controls.values())}) != 4
            or len({row["video_sha256"] for row in (original, *controls.values())}) != 4):
        raise ValueError("Frozen master/comparisons are not distinct original H3 jobs")
    return {key: row["video_sha256"] for key, row in controls.items()}


def check_basis(work, control_hashes):
    records = read(work / "basis.json")
    expected = {"base", *PAINT_IDS, *LIGHT_IDS[1:]}
    if set(records) != expected:
        raise ValueError("Exactly the fresh master, 10 paint and 9 non-neutral light bases are required")
    rows = {}
    for key, entry in records.items():
        basis = work / "basis" / key
        reference = file_hash(basis / "reference.mp4")
        latent = file_hash(basis / "code.latent")
        receipt = entry["receipt"]
        class_types = {n["class_type"] for n in receipt["graph"].values()}
        if (reference != entry["reference_sha256"] or reference != receipt["input_sha256"]
                or latent != receipt["output_sha256"] or reference in control_hashes.values()
                or receipt["operation"] != "encode"
                or class_types != {"VAELoader", "LoadVideo", "GetVideoComponents", "VAEEncode", "SaveLatent"}):
            raise ValueError(f"Basis input/receipt or VAE-only encode mismatch: {key}")
        rows[key] = reference
    if len(set(rows.values())) != len(expected):
        raise ValueError("The registered basis references contain duplicate media")
    return rows


def replay_basis(work, references):
    # Call only the producer's deterministic CPU-only reference functions, on
    # a scratch copy and with the original current master as the sole footage.
    from edit_batch import LIGHTS, PAINTS, load_masks, read_rgb, tone_light, tone_paint, write_reference

    source = work / "sources" / "master.mp4"
    mask_path = work / "structure" / "structure-masks.npz"
    if file_hash(mask_path) != read(work / "orders.json")["structural_mask_sha256"]:
        raise ValueError("The CPU replay mask disagrees with the order ledger")
    masks = load_masks(mask_path)
    pictures = read_rgb(source)
    with TemporaryDirectory(prefix="fresh100-basis-audit-") as tmp:
        scratch = Path(tmp)

        def verify(key, video):
            path = scratch / (key + ".mp4")
            write_reference(path, video)
            if file_hash(path) != references[key]:
                raise ValueError(f"The basis reference did not reproduce from the frozen master: {key}")

        base = scratch / "base.mp4"
        write_reference(base, pictures)
        if file_hash(base) != references["base"]:
            # The first base encode was seeded before the paint builder ran.
            # Match it using its original pad-and-encode path.
            command("ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", source,
                    "-an", "-vf", "tpad=stop_mode=clone:stop=14", "-frames:v", "158",
                    "-c:v", "libx264", "-crf", "12", base)
        if file_hash(base) != references["base"]:
            raise ValueError("The base reference did not reproduce from the frozen master")
        for key, _, rgb, exposure in PAINTS:
            verify(key, tone_paint(pictures, rgb, exposure, masks["paint"]))
        for key, _, gains, exposure, contrast in LIGHTS:
            if key != "neutral":
                verify(key, tone_light(pictures, gains, exposure, contrast, masks["car"], masks["guard"]))
    return len(references)


def check_orders(work):
    plan = read(work / "orders.json")
    rows = plan["orders"]
    expected = {
        subset_id(paint, light): (paint, light) for paint in PAINT_IDS for light in LIGHT_IDS
    }
    actual = {r["id"]: (r["paint_id"], r["light_id"]) for r in rows}
    if len(rows) != 100 or actual != expected:
        raise ValueError("Orders must be the exact 10 × 10 paint/lighting matrix")
    if not all(
        (row["vehicle"], row["location"], row["identity"])
        == ("same_silver_coupe_geometry", "same_coastal_turnout", "same_original_driver") for row in rows
    ):
        raise ValueError("Car geometry, location and driver must all remain frozen")
    if (plan["master_sha256"] != MASTER_SHA256 or plan["previous_batch_as_donor"]
            or plan["comparison_as_donor"] or plan["order_text_tokens"] != 0):
        raise ValueError("Order configuration violates single-new-master and zero derivative text constraints")
    return {r["id"]: r for r in rows}


def check_lineage(work, item, branch):
    folder = work / "variant-work" / item["id"] / branch
    lineage = read(folder / "lineage.json")
    key = item["id"] if branch == "full" else f"{item['id']}-{branch}"
    clip = work / "decoded" / f"{key}.mp4"
    receipt = lineage["vae_decode"]
    latent = file_hash(folder / "variant.latent")
    class_types = {n["class_type"] for n in receipt["graph"].values()}
    if (lineage["task"] != item or lineage["branch"] != branch
            or latent != lineage["variant_latent_sha256"] or latent != receipt["input_sha256"]
            or receipt["operation"] != "decode" or file_hash(clip) != receipt["output_sha256"]
            or class_types != {"VAELoader", "LoadLatent", "VAEDecode", "ImageFromBatch", "CreateVideo", "SaveVideo"}):
        raise ValueError(f"Variant source lineage is invalid: {item['id']}/{branch}")
    patch = lineage["weight_intervention"]
    if branch == "full" and (not patch or patch["projection"] != "post_quant_conv"
                            or patch["rank"] > 1 or patch["equivalence_abs_max"] > 1e-5):
        raise ValueError(f"Full variant is missing its isolated projection evidence: {item['id']}")
    return {"latent_sha256": latent, "vae_output_sha256": receipt["output_sha256"],
            "vae_graph_id": receipt["prompt_id"], "weight_intervention": patch}


def rgb_digest(frames):
    return hashlib.sha256("".join(frames).encode()).hexdigest()


def check_delivery(batch, original, orders):
    receipt = read(batch / "delivery.json")
    delivery = {row["id"]: row for row in receipt["variants"]}
    builds = {build["build_id"]: build for build in receipt["hypit_builds"]}
    if (receipt["status"] != "complete" or len(delivery) != 100 or set(delivery) != set(orders)
            or receipt["variant_count"] != 100 or receipt["master"]["source_sha256"] != original.file_sha256
            or receipt["hypit_external_provider_requests"] != 0
            or len(builds) != len(receipt["hypit_builds"])
            or receipt["hypit_local_operations"] != sum(r["local_operations"] for r in builds.values())):
        raise ValueError("Incomplete delivery or invalid Hypit ledger")
    exp_files = {row["file"] for row in delivery.values()}
    real_files = {p.relative_to(batch).as_posix() for p in (batch / "variants").glob("*.mp4")}
    target_builds = {target: build["build_id"] for build in builds.values() for target in build["targets"]}
    if (exp_files != real_files or len(exp_files) != 100 or set(target_builds) != {"master", *orders}
            or any(target_builds[key] != row["hypit_build_id"] for key, row in delivery.items())
            or receipt["master"]["hypit_build_id"] != target_builds["master"]
            or sum(len(build["targets"]) for build in builds.values()) != 101
            or any(build["external_provider_requests"] or build["local_operations"] != 3 * len(build["targets"])
                   for build in builds.values())):
        raise ValueError("Actual files, delivery targets or local Hypit groups differ from the frozen ledger")
    mother = decode(batch / "master.mp4", SAMPLES)
    if (not expected_clock(mother, audio=True)
            or mother.file_sha256 != receipt["master"]["file_sha256"]
            or mother.audio_sha256 != original.audio_sha256
            or mother.audio["sample_rate"] != original.audio["sample_rate"]
            or mother.audio_sha256 != receipt["audio"]["delivery_decoded_pcm_sha256"]
            or not receipt["audio"]["pcm_identical_to_source"]
            or rgb_digest(mother.frames) != receipt["master"]["decoded_rgb_frames_sha256"]):
        raise ValueError("Independently decoded Hypit mother differs from its own ledger or source audio")
    return receipt, delivery, mother


def check_variant(work, batch, order, branch, final, mother):
    key = order["id"] if branch == "full" else f"{order['id']}-{branch}"
    lineage = check_lineage(work, order, branch)
    path = batch / final["file"] if final else work / "decoded" / f"{key}.mp4"
    video = decode(path, SAMPLES, audio=final is not None)
    if not expected_clock(video, audio=final is not None):
        raise ValueError(f"Unexpected 6s output clock or media layout at {key}")
    picture_digest = rgb_digest(video.frames)
    changed = sum(a != b for a, b in zip(mother.frames, video.frames, strict=True))
    if final and (video.file_sha256 != final["file_sha256"]
                  or lineage["vae_output_sha256"] != final["source_sha256"]
                  or picture_digest != final["decoded_rgb_frames_sha256"]
                  or changed != final["changed_frames_vs_master"]
                  or video.audio_sha256 != mother.audio_sha256
                  or video.audio["sample_rate"] != mother.audio["sample_rate"]
                  or video.audio_samples_per_channel != mother.audio_samples_per_channel):
        raise ValueError(f"Independent Hypit picture/sound/lineage mismatch at {key}")
    return key, video.pictures, {
        "order": order, "branch": branch, **describe_video(video),
        "decoded_picture_sha256": picture_digest, "changed_frames_vs_master": changed,
        "unchanged_consecutive_frames": sum(a == b for a, b in zip(video.frames[:-1], video.frames[1:], strict=True)),
        "lineage": lineage,
    }


def axis_separation(rows, order_map, threshold):
    groups = {}
    for axis, locked, index in (("paint", "light", 0), ("light", "paint", 1)):
        paired = []
        for left, right in combinations(rows, 2):
            if order_map[left][f"{locked}_id"] != order_map[right][f"{locked}_id"]:
                continue
            if axis == "paint":
                x = rows[left]["paint_median"]
                y = rows[right]["paint_median"]
                distance = float(np.linalg.norm(x-y))
            else:
                x = rows[left]["sky_median"]
                y = rows[right]["sky_median"]
                distance = float(np.linalg.norm(x-y))
            paired.append({"a": left, "b": right, "median_probe_rgb_l2": round(distance, 6)})
        paired.sort(key=lambda entry: entry["median_probe_rgb_l2"])
        groups[axis] = {
            "matched_pairs": len(paired), "weak_pair_alert_threshold_rgb_l2": threshold[index],
            "weak_pairs": sum(p["median_probe_rgb_l2"] <= threshold[index] for p in paired),
            "closest_pairs": paired[:12],
        }
    return groups


def manual_reviews(path, available):
    rows = read(path) if path else {}
    if set(rows) - set(available):
        raise ValueError("Manual observations must reference decoded outputs or known comparisons")
    allowed = ("sampled_acceptable", "needs_revision", "indeterminate")
    for key, row in rows.items():
        if row["status"] not in allowed or not row.get("notes"):
            raise ValueError(f"Manual review must have sampling status and notes: {key}")
        if row.get("coverage") not in ("five_same_time_frames", "one_same_time_frame", "full_motion_and_audio"):
            raise ValueError(f"Missing explicit manual observation coverage: {key}")
    return rows


def audit(work, batch, out, phase, jobs, observation_path, replay, upstream_path):
    original = decode(work / "sources" / "master.mp4", SAMPLES)
    if not expected_clock(original, audio=True):
        raise ValueError("Unexpected frozen master's media layout")
    direct_hashes = check_sources(work, original)
    basis = check_basis(work, direct_hashes)
    orders = check_orders(work)
    reproduced = replay_basis(work, basis) if replay else None
    final_receipt, final, mother = check_delivery(batch, original, orders) if phase == "delivery" else ({}, {}, original)
    if phase == "pilot":
        todo = [(orders[key], branch) for key in PILOT_IDS for branch in ("full", "no_weight", "uncontrolled")]
    else:
        todo = [(order, "full") for order in orders.values()]

    def evaluate(job):
        order, branch = job
        return check_variant(work, batch, order, branch, final.get(order["id"]), mother)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        records = list(pool.map(evaluate, todo))

    geom_reference = topology_fingerprint(original.pictures)
    semantic_probes = {}
    descriptors = {}
    pictures = {}
    measurements = {}
    for key, images, sample in records:
        proxy = proxy_metrics(original.pictures, images)
        for row, image in zip(proxy["per_frame"], images, strict=True):
            row["far_sky_median_rgb"] = np.median(image[:45].reshape(-1, 3), axis=0).tolist()
        sample["pixel_proxies"] = proxy
        sample["aligned_glass_and_wheel_gradient_cosines"] = topology_similarity(geom_reference, images)
        pictures[key] = images
        measurements[key] = sample
        if sample["branch"] == "full":
            descriptors[key] = descriptor(images)
            semantic_probes[key] = {
                "paint_median": np.median([r["paint_median_rgb"] for r in proxy["per_frame"]], axis=0),
                "sky_median": np.median([r["far_sky_median_rgb"] for r in proxy["per_frame"]], axis=0),
            }
    full = [sample for _, _, sample in records if sample["branch"] == "full"]
    if (len({r["decoded_picture_sha256"] for r in full}) != len(full)
            or len({r["lineage"]["latent_sha256"] for r in full}) != len(full)
            or len({r["lineage"]["vae_graph_id"] for r in full}) != len(full)):
        raise ValueError("Distinct requested combinations share pixel, tensor or executed VAE evidence")
    if any(r["lineage"]["vae_output_sha256"] in direct_hashes.values() for r in full):
        raise ValueError("An independent direct comparison entered the variant output ledger")
    upstream_match_count = None
    if upstream_path:
        upstream = read(upstream_path)
        if (phase != "delivery" or upstream["phase"] != "vae" or set(upstream["outputs"]) != set(descriptors)
                or upstream["frozen_new_master_sha256"] != original.file_sha256
                or any(sample["lineage"] != upstream["outputs"][key]["lineage"]
                       for key, sample in measurements.items())):
            raise ValueError("Prior VAE readback does not record the exact inputs to Hypit delivery")
        upstream_match_count = sum(
            sample["decoded_picture_sha256"] == upstream["outputs"][key]["decoded_picture_sha256"]
            for key, sample in measurements.items()
        )

    threshold = 1.0
    neighbors, weak = nearest(descriptors, threshold)
    native_compare = {
        key: decode(work / "sources" / (key + ".mp4"), SAMPLES, audio=False).pictures
        for key in DIRECT_IDS
    }
    observations = manual_reviews(observation_path, {*pictures, *native_compare, "master"})
    descriptions = {key: f"{r['paint_zh']} / {r['light_zh']}" for key, r in orders.items()}
    out.mkdir(parents=True, exist_ok=True)
    keys = list(descriptors)
    for index in range(0, len(keys), 25):
        page = {key: pictures[key] for key in keys[index:index+25]}
        make_catalog(page, descriptions, out / f"catalog-{index+1:03d}.jpg")
    if phase == "pilot":
        for key in PILOT_IDS:
            base = [("母版银灰", original.pictures), ("潜变量差值", pictures[f"{key}-uncontrolled"]),
                    ("加入结构约束", pictures[f"{key}-no_weight"]), ("再加隔离权重", pictures[key])]
            if key in ("variant-001", "variant-015", "variant-028"):
                control = DIRECT_IDS[("variant-001", "variant-015", "variant-028").index(key)]
                base.append(("独立原 H3 对照", native_compare[control]))
            make_comparison(base, out / f"pilot-{key}.jpg")
    else:
        compare = [("母版银灰", original.pictures)]
        for key, direct, title in zip(("variant-001", "variant-011", "variant-021"), DIRECT_IDS,
                                      ("红", "蓝", "绿"), strict=True):
            compare.extend([(f"潜空间{title}·中性光", pictures[key]), (f"原 H3{title}·对照", native_compare[direct])])
        make_comparison(compare, out / "direct-vs-latent.jpg")

    report = {
        "phase": phase, "frozen_new_master_sha256": original.file_sha256,
        "source_roles": {"derivative_inputs": ["fresh master only"], "evaluation_only": direct_hashes},
        "derived_basis_reference_sha256s": basis,
        "exact_cpu_recreated_reference_count": reproduced,
        "clock": {"frames": 144, "fps": 24, "seconds": 6, "width": 384, "height": 256,
                  "preserved_picture_range": None, "shared_audio": phase == "delivery"},
        "registered_order_count": len(orders), "actual_independent_outputs_checked": len(full),
        "independent_protected_pcm_checks_passed": len(full) if phase == "delivery" else 0,
        "actual_ablations_checked": len(records)-len(full),
        "unique_decoded_pictures": len({r["decoded_picture_sha256"] for r in full}),
        "unique_edited_latents": len({r["lineage"]["latent_sha256"] for r in full}),
        "delivered_picture_matches_vae_input_exact_count": upstream_match_count,
        "direct_h3_calls_for_this_review": 0,
        "hypit_local_operations": final_receipt.get("hypit_local_operations"),
        "audio_sha256_48khz_stereo_pcm16": mother.audio_sha256,
        "sampling_frames_zero_based": list(SAMPLES),
        "near_duplicate_heuristic": {
            "method": "RGB absolute difference in five independently decoded area-reduced 48×32 samples",
            "whole_image_mae_alert_threshold_0_255": threshold,
            "closest_neighbor_per_order": neighbors,
            "weak_pairs": weak,
        },
        "attribute_probe_separation": axis_separation(semantic_probes, orders, (6.0, 4.0)),
        "manual_observations": observations,
        "visual_review_coverage": {
            "full_parameter_outputs_with_observation": sum(key in observations for key in descriptors),
            "scope_counts": dict(Counter(observations[key]["coverage"] for key in descriptors if key in observations)),
            "status_counts": dict(Counter(observations[key]["status"] for key in descriptors if key in observations)),
        },
        "product_or_full_motion_accepted": None,
        "scope": [
            "Paint × lighting recipes preserve the same intended car, driver and location.",
            "The entire 6-second picture is eligible for editing. Protected regions are quality targets, not exact RGB invariants.",
            "Technical decode, exact/canonical audio match, SHA lineage and distinct pixels do not establish semantic or business acceptability.",
            "The distance and edge probes triage weak differences and altered detail. They do not identify a car, person or a real time/location.",
        ],
        "outputs": measurements,
    }
    temp = out / "review.json.part"
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(out / "review.json")
    print(f"{phase}: checked {len(full)} independent edits, "
          f"{len(records)-len(full)} ablations, {len(weak)} near-duplicate pairs; "
          f"summary and contact sheets in {out}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "vae", "delivery"))
    parser.add_argument("--work", type=Path, default=ROOT / ".runtime/fresh100")
    parser.add_argument("--batch", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--replay-basis", action="store_true",
                        help="Regenerate and digest-match the 20 basis inputs using the fresh master and frozen masks")
    parser.add_argument("--upstream-audit", type=Path,
                        help="Independently audited raw VAE pictures for exact comparison to Hypit delivery")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    audit(args.work.resolve(), (args.batch or args.work / "delivery").resolve(),
          args.out.resolve(), args.phase, args.jobs, args.observations, args.replay_basis, args.upstream_audit)


if __name__ == "__main__":
    main()

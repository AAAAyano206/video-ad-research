#!/usr/bin/env python3
"""Verify Q/K write-back records and measure their decoded media effects.

The comparison frame is frozen here before the write-back media are scored.
All pixel metrics use every decoded RGB24 sample from every frame.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
DEFAULT_RESULTS = HERE / "results"
DEFAULT_OUTPUT = DEFAULT_RESULTS / "analysis"
SCENES = (
    "overcast-tram-depot-23101",
    "sunlit-glass-arcade-23104",
    "covered-ferry-exit-23107",
)
ROLES = ("same-target", "early-base", "mid-base")
EXPECTED_BLOCK = {"same-target": 25, "early-base": 0, "mid-base": 25}
EXPECTED_STEP = 0
FIGURE_SCENE = "sunlit-glass-arcade-23104"
FIGURE_ROLE = "mid-base"
FIGURE_FRAME = 72
FIGURE_DIFF_GAIN = 20
WIDTH, HEIGHT, FRAMES, FPS = 384, 256, 144, 24


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"expected a JSON object: {path}")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def display_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        staged = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(staged, path)


def ffprobe(path: Path) -> dict:
    result = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    data = json.loads(result)
    video = next(
        stream for stream in data["streams"] if stream["codec_type"] == "video"
    )
    audio = next(
        stream for stream in data["streams"] if stream["codec_type"] == "audio"
    )
    frames = int(video["nb_frames"])
    require(
        (video["width"], video["height"], video["avg_frame_rate"], frames)
        == (WIDTH, HEIGHT, f"{FPS}/1", FRAMES),
        f"unexpected video shape, rate, or frame count: {path}",
    )
    require(int(audio["channels"]) == 2, f"unexpected PCM channel count: {path}")
    return {
        "width": WIDTH,
        "height": HEIGHT,
        "fps": FPS,
        "frames": frames,
        "duration_s": float(data["format"]["duration"]),
        "audio_channels": 2,
        "audio_sample_rate": int(audio["sample_rate"]),
    }


def decode_rgb(path: Path) -> np.ndarray:
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-pix_fmt",
            "rgb24",
            "-c:v",
            "rawvideo",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    expected = FRAMES * HEIGHT * WIDTH * 3
    require(len(raw) == expected, f"unexpected decoded RGB byte count: {path}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(FRAMES, HEIGHT, WIDTH, 3)


def decode_pcm(path: Path) -> np.ndarray:
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-c:a",
            "pcm_s16le",
            "-f",
            "s16le",
            "-",
        ]
    )
    require(len(raw) % 4 == 0, f"unaligned stereo PCM payload: {path}")
    return np.frombuffer(raw, dtype="<i2").reshape(-1, 2)


def pixel_comparison(reference: np.ndarray, candidate: np.ndarray) -> dict:
    require(reference.shape == candidate.shape, "RGB arrays differ in shape")
    delta = np.abs(reference.astype(np.int16) - candidate.astype(np.int16))
    changed = np.any(delta != 0, axis=(1, 2, 3))
    changed_numbers = np.flatnonzero(changed)
    per_frame = delta.reshape(FRAMES, -1)
    return {
        "exact": bool(not changed.any()),
        "rgb_samples": int(delta.size),
        "mae_255_units": float(delta.mean()),
        "mae_normalized_0_to_1": float(delta.mean() / 255.0),
        "max_abs_255_units": int(delta.max()),
        "changed_frames": int(changed.sum()),
        "first_changed_frame_0_based": (
            int(changed_numbers[0]) if len(changed_numbers) else None
        ),
        "per_frame_mae_255_units": [float(value) for value in per_frame.mean(axis=1)],
    }


def audio_comparison(reference: np.ndarray, candidate: np.ndarray) -> dict:
    require(reference.shape == candidate.shape, "decoded PCM arrays differ in shape")
    delta = reference.astype(np.int32) - candidate.astype(np.int32)
    squared = delta.astype(np.float64) ** 2
    return {
        "exact": bool(np.array_equal(reference, candidate)),
        "sample_frames": int(reference.shape[0]),
        "channels": int(reference.shape[1]),
        "s16_samples": int(reference.size),
        "mse_s16_units_squared": float(squared.mean()),
        "max_abs_s16_units": int(np.abs(delta).max()),
    }


def nested_values(value: object, key: str) -> list[object]:
    found = []
    if isinstance(value, dict):
        for name, child in value.items():
            if name == key:
                found.append(child)
            found.extend(nested_values(child, key))
    elif isinstance(value, list):
        for child in value:
            found.extend(nested_values(child, key))
    return found


def one_int(record: dict, names: tuple[str, ...], label: str) -> int:
    values = [value for name in names for value in nested_values(record, name)]
    values = [value for value in values if type(value) is int]
    require(values, f"override record lacks integer {label}")
    require(
        len(set(values)) == 1, f"override record has inconsistent {label}: {values}"
    )
    return values[0]


def one_number(record: dict, names: tuple[str, ...], label: str) -> float:
    values = [value for name in names for value in nested_values(record, name)]
    values = [float(value) for value in values if type(value) in (int, float)]
    require(values, f"override record lacks numeric {label}")
    require(
        len(set(values)) == 1, f"override record has inconsistent {label}: {values}"
    )
    return values[0]


def one_bool(record: dict, names: tuple[str, ...], label: str) -> bool:
    values = [value for name in names for value in nested_values(record, name)]
    values = [value for value in values if type(value) is bool]
    require(values, f"override record lacks boolean {label}")
    require(
        len(set(values)) == 1, f"override record has inconsistent {label}: {values}"
    )
    return values[0]


def validate_override(folder: Path, role: str) -> dict:
    paths = sorted(folder.glob("rank-*.json"))
    require(len(paths) == 2, f"expected two SP rank records: {folder}")
    records = [read_json(path) for path in paths]
    case, folder_role = folder.name.rsplit("--", 1)
    require(folder_role == role, f"override role/path mismatch: {folder}")
    source_role = "target" if role == "same-target" else "capture-a"
    for record in records:
        require(
            record.get("schema") == "h3-token-qk-writeback.v1"
            and record.get("request_id") == folder.name
            and record.get("case") == case
            and record.get("role") == role
            and record.get("source_role") == source_role
            and record.get("world_size") == 2,
            f"override registration differs from the frozen request: {folder}",
        )
    ranks = [one_int(record, ("rank", "sp_rank"), "rank") for record in records]
    require(sorted(ranks) == [0, 1], f"unexpected SP ranks in {folder}: {ranks}")
    blocks = [one_int(record, ("block", "block_index"), "block") for record in records]
    steps = [
        one_number(record, ("t_v", "step", "step_index"), "step") for record in records
    ]
    require(
        set(blocks) == {EXPECTED_BLOCK[role]} and set(steps) == {EXPECTED_STEP},
        f"override applied at an unexpected layer or step: {folder}",
    )
    counts = [
        one_int(
            record,
            (
                "written_token_heads",
                "overridden_token_heads",
                "write_count",
                "written_rows",
                "override_count",
                "local_token_head_rows",
            ),
            "write count",
        )
        for record in records
    ]
    require(
        all(count > 0 for count in counts) and sum(counts) == 384,
        f"expected 192 positions x 2 heads across both ranks: {folder}",
    )
    for record, count in zip(records, counts, strict=True):
        require(
            record.get("selected_positions_global") == 192
            and record.get("selected_heads") == [0, 28]
            and record.get("qk_values_per_row") == 256
            and record.get("current_matches_frozen_target_before") == count
            and record.get("readback_matches_source") == count,
            f"override effective-sample or exact-match count differs: {folder}",
        )
    exact = [
        one_bool(
            record,
            (
                "readback_bit_exact",
                "write_readback_exact",
                "after_bit_exact",
                "all_written_values_exact",
                "readback_matches_source_all",
            ),
            "write readback exact",
        )
        for record in records
    ]
    require(all(exact), f"override write did not read back exactly: {folder}")
    current_target = [
        one_bool(
            record,
            (
                "current_matches_archived_target",
                "current_target_matches_capture",
                "current_values_match_target_archive",
                "prewrite_matches_target",
                "current_matches_frozen_target_all",
            ),
            "current target capture match",
        )
        for record in records
    ]
    require(
        all(current_target),
        f"current Q/K does not match frozen target capture: {folder}",
    )
    before_different = []
    for record in records:
        values = []
        for name in (
            "prewrite_different_token_heads",
            "different_before_write",
            "before_different_count",
            "prewrite_changed_rows",
            "different_from_source_before",
        ):
            values.extend(nested_values(record, name))
        integers = [value for value in values if type(value) is int]
        require(integers, f"override record lacks pre-write difference count: {folder}")
        require(
            len(set(integers)) == 1,
            f"inconsistent pre-write difference count: {folder}",
        )
        before_different.append(integers[0])
    hashes = {}
    for path in paths:
        record = read_json(path)
        hash_fields = {
            key: value
            for key, value in record.items()
            if "sha256" in key and isinstance(value, (str, dict))
        }
        require(
            hash_fields,
            f"override record lacks source or implementation hashes: {path}",
        )
        hashes[path.name] = {"record_sha256": sha256(path), **hash_fields}
    rank_details = []
    for path, record, count, different in zip(
        paths, records, counts, before_different, strict=True
    ):
        rank_details.append(
            {
                "record": path.name,
                "rank": one_int(record, ("rank", "sp_rank"), "rank"),
                "block": one_int(record, ("block", "block_index"), "block"),
                "step_t_v": one_number(record, ("t_v", "step", "step_index"), "step"),
                "effective_token_head_rows": count,
                "qk_values_per_row": one_int(
                    record, ("qk_values_per_row",), "Q/K values per row"
                ),
                "effective_qk_values": count
                * one_int(record, ("qk_values_per_row",), "Q/K values per row"),
                "different_from_source_before": different,
                "current_matches_frozen_target_all": True,
                "readback_matches_source_all": True,
            }
        )
    return {
        "records": [path.name for path in paths],
        "ranks": ranks,
        "block": blocks[0],
        "step_t_v": steps[0],
        "written_token_heads": int(sum(counts)),
        "prewrite_different_token_heads": int(sum(before_different)),
        "readback_bit_exact": True,
        "current_matches_frozen_target": True,
        "rank_details": rank_details,
        "hashes": hashes,
    }


def font(size: int) -> ImageFont.FreeTypeFont:
    for candidate in (
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    raise ValueError("a Chinese font is required for the report figure")


def make_figure(
    output: Path,
    reference: np.ndarray,
    candidate: np.ndarray,
    summary: dict,
) -> None:
    canvas = Image.new("RGB", (1460, 742), "white")
    draw = ImageDraw.Draw(canvas)
    ink, teal, orange = "#17394A", "#006F73", "#B6542D"
    draw.text(
        (24, 16), "首步中间层局部 Q/K 写回后，成片变了多少？", font=font(36), fill=ink
    )
    frames = [
        ("精确目标", reference[FIGURE_FRAME]),
        ("局部写回", candidate[FIGURE_FRAME]),
    ]
    for index, (title, frame) in enumerate(frames):
        x = 25 + index * 480
        draw.text((x, 76), f"{title}  帧 {FIGURE_FRAME}", font=font(24), fill=ink)
        canvas.paste(Image.fromarray(frame).resize((456, 304)), (x, 112))
    delta = np.abs(
        reference[FIGURE_FRAME].astype(np.int16)
        - candidate[FIGURE_FRAME].astype(np.int16)
    )
    amplified = np.clip(delta * FIGURE_DIFF_GAIN, 0, 255).astype(np.uint8)
    draw.text(
        (985, 76),
        f"绝对差 × {FIGURE_DIFF_GAIN}",
        font=font(24),
        fill=ink,
    )
    canvas.paste(Image.fromarray(amplified).resize((456, 304)), (985, 112))
    draw.line((24, 448, 1432, 448), fill="#A8B8BB", width=2)
    draw.text((24, 468), "三场景完整媒体核验", font=font(27), fill=ink)
    x_positions = (24, 505, 986)
    labels = {
        "same-target": "同源写回",
        "early-base": "首层写回母版",
        "mid-base": "中间层写回母版",
    }
    for x, role in zip(x_positions, ROLES):
        aggregate = summary["aggregate"][role]
        color = teal if aggregate["rgb_exact_cases"] == len(SCENES) else orange
        draw.text((x, 520), labels[role], font=font(24), fill=ink)
        draw.text(
            (x, 562),
            f"画面完全一致 {aggregate['rgb_exact_cases']}/{len(SCENES)}",
            font=font(23),
            fill=color,
        )
        draw.text(
            (x, 604),
            f"音轨逐样本一致 {aggregate['pcm_exact_cases']}/{len(SCENES)}",
            font=font(23),
            fill=teal if aggregate["pcm_exact_cases"] == len(SCENES) else orange,
        )
        draw.text(
            (x, 646),
            f"RGB MAE {aggregate['mae_255_units_all_samples']:.6f}（0–255 单位）",
            font=font(20),
            fill=ink,
        )
        draw.text(
            (x, 688),
            f"PCM MSE {aggregate['pcm_mse_s16_units_squared']:.2f}（s16²）",
            font=font(20),
            fill=ink,
        )
    canvas.save(output, quality=94)


def score(results: Path, output: Path) -> None:
    require(results.is_dir(), f"write-back results do not exist: {results}")
    source_runs = PILOT / "results" / "runs"
    run_root = results / "runs"
    override_root = results / "overrides"
    by_scene = {}
    decoded = {}
    source_hashes = {}
    for scene in SCENES:
        reference_path = source_runs / f"{scene}--target" / "video.mp4"
        require(
            reference_path.is_file(), f"missing frozen target video: {reference_path}"
        )
        reference_info = ffprobe(reference_path)
        reference_rgb = decode_rgb(reference_path)
        reference_pcm = decode_pcm(reference_path)
        source_hashes[str(reference_path.relative_to(PILOT))] = sha256(reference_path)
        decoded[scene, "target"] = reference_rgb
        roles = {}
        for role in ROLES:
            folder = run_root / f"{scene}--{role}"
            video = folder / "video.mp4"
            receipt = folder / "receipt.json"
            require(
                video.is_file() and receipt.is_file(),
                f"incomplete write-back media: {folder}",
            )
            media_receipt = read_json(receipt)
            require(
                media_receipt.get("video_sha256") == sha256(video),
                f"write-back media receipt mismatch: {video}",
            )
            candidate_info = ffprobe(video)
            require(candidate_info == reference_info, f"media layout changed: {video}")
            candidate_rgb = decode_rgb(video)
            candidate_pcm = decode_pcm(video)
            decoded[scene, role] = candidate_rgb
            override = validate_override(override_root / f"{scene}--{role}", role)
            rgb_result = pixel_comparison(reference_rgb, candidate_rgb)
            pcm_result = audio_comparison(reference_pcm, candidate_pcm)
            if (
                role in ("same-target", "early-base")
                and not override["prewrite_different_token_heads"]
            ):
                require(
                    rgb_result["exact"] and pcm_result["exact"],
                    f"bit-identical {role} control changed decoded media: {video}",
                )
            roles[role] = {
                "video": display_path(video, HERE),
                "video_sha256": sha256(video),
                "prompt_id": media_receipt.get("prompt_id"),
                "media": candidate_info,
                "rgb": rgb_result,
                "pcm": pcm_result,
                "override": override,
            }
            source_hashes[display_path(video, HERE)] = sha256(video)
            source_hashes[display_path(receipt, HERE)] = sha256(receipt)
        by_scene[scene] = roles
    aggregate = {}
    for role in ROLES:
        rows = [by_scene[scene][role] for scene in SCENES]
        total_rgb_samples = sum(row["rgb"]["rgb_samples"] for row in rows)
        weighted_abs = sum(
            row["rgb"]["mae_255_units"] * row["rgb"]["rgb_samples"] for row in rows
        )
        aggregate[role] = {
            "cases": len(rows),
            "rgb_exact_cases": sum(row["rgb"]["exact"] for row in rows),
            "pcm_exact_cases": sum(row["pcm"]["exact"] for row in rows),
            "changed_frames": sum(row["rgb"]["changed_frames"] for row in rows),
            "total_frames": FRAMES * len(rows),
            "mae_255_units_all_samples": float(weighted_abs / total_rgb_samples),
            "mae_normalized_0_to_1_all_samples": float(
                weighted_abs / total_rgb_samples / 255.0
            ),
            "max_abs_255_units": max(row["rgb"]["max_abs_255_units"] for row in rows),
            "pcm_s16_samples": sum(row["pcm"]["s16_samples"] for row in rows),
            "pcm_mse_s16_units_squared": float(
                sum(
                    row["pcm"]["mse_s16_units_squared"] * row["pcm"]["s16_samples"]
                    for row in rows
                )
                / sum(row["pcm"]["s16_samples"] for row in rows)
            ),
            "pcm_max_abs_s16_units": max(
                row["pcm"]["max_abs_s16_units"] for row in rows
            ),
            "written_token_heads": sum(
                row["override"]["written_token_heads"] for row in rows
            ),
            "prewrite_different_token_heads": sum(
                row["override"]["prewrite_different_token_heads"] for row in rows
            ),
        }
    require(
        aggregate["same-target"]["rgb_exact_cases"] == len(SCENES)
        and aggregate["same-target"]["pcm_exact_cases"] == len(SCENES),
        "same-source Q/K control changed decoded media",
    )
    summary = {
        "schema_version": 1,
        "scope": {
            "scenes": list(SCENES),
            "roles": list(ROLES),
            "unit": "six-second original-H3 target video",
            "comparison": "each write-back output versus the corresponding frozen target output",
        },
        "measurement": {
            "rgb": "all 144 decoded RGB24 frames; MAE is reported in 0-255 channel-value units and again normalized by 255",
            "pcm": "full decoded stereo signed-16-bit PCM at the source sample rate; MSE is in squared s16 sample units",
            "frame_numbering": "zero-based",
            "figure": {
                "scene": FIGURE_SCENE,
                "role": FIGURE_ROLE,
                "frame_0_based": FIGURE_FRAME,
                "absolute_difference_gain": FIGURE_DIFF_GAIN,
                "selection": "fixed in source before formal media were scored",
            },
            "controls": "same-target is an exact audio/video control; early-base is also an exact control only where every sampled Q/K row was already bit-identical before writeback",
            "interpretation": "pixel or PCM changes from a real writeback are execution effects, not a quality grade or an infrastructure failure; no acceleration was measured",
        },
        "scenes": by_scene,
        "aggregate": aggregate,
        "source_sha256": source_hashes,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "score.json", summary)
    make_figure(
        output / "comparison.jpg",
        decoded[FIGURE_SCENE, "target"],
        decoded[FIGURE_SCENE, FIGURE_ROLE],
        summary,
    )
    write_json(
        output / "receipt.json",
        {
            "status": "passed",
            "score_sha256": sha256(output / "score.json"),
            "figure_sha256": sha256(output / "comparison.jpg"),
            "same_target_rgb_exact": aggregate["same-target"]["rgb_exact_cases"],
            "same_target_pcm_exact": aggregate["same-target"]["pcm_exact_cases"],
            "early_base_pcm_exact": aggregate["early-base"]["pcm_exact_cases"],
            "mid_base_pcm_exact": aggregate["mid-base"]["pcm_exact_cases"],
        },
    )
    print(
        json.dumps(
            {
                role: {
                    "rgb_exact_cases": aggregate[role]["rgb_exact_cases"],
                    "pcm_exact_cases": aggregate[role]["pcm_exact_cases"],
                    "changed_frames": aggregate[role]["changed_frames"],
                    "mae_255_units": aggregate[role]["mae_255_units_all_samples"],
                }
                for role in ROLES
            },
            ensure_ascii=False,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    score(args.results.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()

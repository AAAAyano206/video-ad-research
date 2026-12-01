"""Compose one freshly generated H3 shot into the live 18-second Hypit ad.

The adapter deliberately keeps H3 generation and local composition separate.  Its
input is a completed MP4 from ModelArts.  The selected shot's archived audio is
then bound to that video before Hypit resolves, normalizes, renders, and exports
the three-shot ad.  The returned path is therefore always a real Hypit build.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

ENGINE = Path(__file__).resolve().parent
STUDIO = ENGINE.parent
ROOT = STUDIO.parent
WORKBENCH = ROOT / "lienyu-h3-ad-workbench"
COMPOSE = WORKBENCH / "compose.py"
HYPIT_ROOT = ROOT / "hypit-upstream-main"
HYPIT = HYPIT_ROOT / "hypit"
FFMPEG = Path(shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg")
FFPROBE = Path(shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe")

BASE_SHOTS = {
    "opening": WORKBENCH / "r2/results/runs/concrete-studio-12102--base/video.mp4",
    "insert": WORKBENCH / "results/runs/river-insert--base/video.mp4",
    "closing": WORKBENCH / "r2/results/runs/dusk-service-bay-12104--base/video.mp4",
}
SCENE_INDEX = {"opening": 0, "closing": 2}


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _new_attempt(work: Path) -> tuple[str, Path, int]:
    attempts = work / "hypit-attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    previous = [path for path in attempts.iterdir() if path.is_dir()]
    legacy = work / "hypit"
    if legacy.is_dir() and any(legacy.iterdir()):
        previous.append(legacy)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    attempt_id = f"attempt-{stamp}-{os.getpid()}"
    return attempt_id, attempts / attempt_id, len(previous)


def _emit(emit: Callable[..., object] | None, stage: str, message: str, **fields: object) -> None:
    if emit is not None:
        emit(stage, message, **fields)


def _probe(path: Path) -> dict:
    run = subprocess.run(
        [
            str(FFPROBE),
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=40,
    )
    payload = json.loads(run.stdout)
    video = next(
        (
            stream
            for stream in payload["streams"]
            if stream["codec_type"] == "video"
            and not stream.get("disposition", {}).get("attached_pic")
        ),
        None,
    )
    audio = next(
        (stream for stream in payload["streams"] if stream["codec_type"] == "audio"),
        None,
    )
    if video is None:
        raise ValueError(f"generated file has no moving video stream: {path}")
    duration = float(video.get("duration") or payload["format"]["duration"])
    return {
        "path": str(path),
        "sha256": _digest(path),
        "video_codec": video["codec_name"],
        "width": int(video["width"]),
        "height": int(video["height"]),
        "fps": video.get("avg_frame_rate"),
        "frames": int(video["nb_frames"])
        if video.get("nb_frames", "N/A").isdigit()
        else None,
        "duration_seconds": duration,
        "audio": None
        if audio is None
        else {
            "codec": audio["codec_name"],
            "channels": int(audio["channels"]),
            "rate": int(audio["sample_rate"]),
        },
    }


def _raw_hash(path: Path, stream: str) -> str:
    if stream == "audio":
        mapping = ["-map", "0:a:0", "-c:a", "pcm_s16le", "-f", "s16le"]
    else:
        mapping = ["-map", "0:v:0", "-pix_fmt", "rgb24", "-f", "rawvideo"]
    process = subprocess.Popen(
        [str(FFMPEG), "-nostdin", "-v", "error", "-i", str(path), *mapping, "-"],
        stdout=subprocess.PIPE,
    )
    assert process.stdout is not None
    hashed = hashlib.sha256()
    while chunk := process.stdout.read(1024 * 1024):
        hashed.update(chunk)
    if process.wait(timeout=60):
        raise RuntimeError(f"could not decode {stream} stream: {path}")
    return hashed.hexdigest()


def _visual_match(source: Path, final: Path, timeline_start: int) -> dict:
    """Verify that the rendered six-second window visibly contains ``source``.

    The template uses ``fit=contain`` on a 768x432 black canvas.  Reconstructing
    that placement with ffmpeg gives us a useful decoded-pixel check while
    allowing for the browser renderer and H.264 re-encoding.
    """

    filter_graph = (
        f"[0:v]trim=start={timeline_start}:end={timeline_start + 6},"
        "setpts=PTS-STARTPTS[rendered];"
        "[1:v]scale=768:432:force_original_aspect_ratio=decrease:"
        "force_divisible_by=2,pad=768:432:(ow-iw)/2:(oh-ih)/2:color=black,"
        "setsar=1,setpts=PTS-STARTPTS[reference];"
        "[rendered][reference]psnr=shortest=1"
    )
    run = subprocess.run(
        [
            str(FFMPEG),
            "-nostdin",
            "-v",
            "info",
            "-i",
            str(final),
            "-i",
            str(source),
            "-filter_complex",
            filter_graph,
            "-an",
            "-f",
            "null",
            "-",
        ],
        text=True,
        capture_output=True,
        check=False,
        timeout=90,
    )
    if run.returncode:
        raise RuntimeError(f"could not compare rendered shot pixels: {run.stderr.strip()}")
    matches = re.findall(r"PSNR .*?average:([0-9.]+)", run.stderr)
    if not matches:
        raise RuntimeError("ffmpeg did not report a PSNR for the rendered shot")
    score = float(matches[-1])
    threshold = 30.0
    return {
        "method": "decoded RGB-equivalent PSNR after contain-fit reconstruction",
        "timeline_start_seconds": timeline_start,
        "average_psnr_db": score,
        "acceptance_threshold_db": threshold,
        "matched": score >= threshold,
    }


def _hypit_version() -> str:
    run = subprocess.run(
        [str(HYPIT), "--version"],
        cwd=HYPIT_ROOT,
        text=True,
        capture_output=True,
        check=False,
        timeout=20,
    )
    if run.returncode:
        detail = (run.stderr or run.stdout).strip()
        raise RuntimeError(f"Hypit CLI is unavailable: {detail}")
    return run.stdout.strip()


def _chrome() -> Path | None:
    explicit = next(
        (
            os.environ[name]
            for name in ("HYPIT_CHROME", "CHROME_PATH", "CHROME_EXECUTABLE_PATH")
            if os.environ.get(name)
        ),
        None,
    )
    playwright = sorted(
        (Path.home() / "Library/Caches/ms-playwright").glob(
            "chromium-*/chrome-mac*/Google Chrome for Testing.app/Contents/MacOS/"
            "Google Chrome for Testing"
        ),
        reverse=True,
    )
    candidates = [
        Path(explicit).expanduser() if explicit else None,
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
        *playwright,
    ]
    return next((path.resolve() for path in candidates if path and path.is_file()), None)


def health() -> dict:
    """Return readiness for the local composition half of the live pipeline."""

    required = [COMPOSE, HYPIT, FFMPEG, FFPROBE, *BASE_SHOTS.values()]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        return {"ok": False, "detail": "missing local render dependency", "missing": missing}
    try:
        version = _hypit_version()
    except (OSError, subprocess.SubprocessError, RuntimeError) as error:
        return {"ok": False, "detail": str(error)}
    if version != "0.3.3":
        return {
            "ok": False,
            "detail": f"unexpected Hypit version {version}; expected 0.3.3",
        }
    return {
        "ok": True,
        "detail": "Hypit 0.3.3 and the three-shot live template are ready",
        "hypit_version": version,
        "chrome": str(_chrome() or "auto"),
    }


def _bind_original_audio(work: Path, generated: Path, scene: str) -> tuple[Path, dict]:
    source = BASE_SHOTS[scene]
    output = work / "generated-with-original-audio.mp4"
    run = subprocess.run(
        [
            str(FFMPEG),
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(generated),
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-map_metadata",
            "-1",
            "-movflags",
            "+faststart",
            str(output),
        ],
        text=True,
        capture_output=True,
        check=False,
        timeout=90,
    )
    if run.returncode:
        detail = (run.stderr or run.stdout).strip()
        raise RuntimeError(f"could not bind the archived shot audio: {detail}")
    generated_info = _probe(generated)
    bound_info = _probe(output)
    if not 5.9 <= bound_info["duration_seconds"] <= 6.1:
        raise RuntimeError(
            f"generated shot is {bound_info['duration_seconds']:.3f}s; the template requires 6s"
        )
    if generated_info["fps"] != "24/1" or generated_info["frames"] != 144:
        raise RuntimeError(
            "generated shot must contain exactly 144 frames at 24 fps for the six-second slot"
        )
    original_pcm = _raw_hash(source, "audio")
    bound_pcm = _raw_hash(output, "audio")
    if original_pcm != bound_pcm:
        raise RuntimeError("the generated shot did not retain the archived PCM audio")
    return output, {
        "generated": generated_info,
        "bound": bound_info,
        "archived_audio_source": str(source),
        "archived_audio_sha256": _digest(source),
        "decoded_pcm_sha256": bound_pcm,
        "audio_preserved_exactly": True,
    }


def render(
    work: Path,
    generated: Path,
    options: dict,
    emit: Callable[..., object] | None = None,
) -> Path:
    """Bind one ModelArts result and export a verified, playable 18-second ad."""

    work = Path(work).expanduser().resolve()
    generated = Path(generated).expanduser().resolve(strict=True)
    if generated.suffix.lower() != ".mp4":
        raise ValueError("ModelArts output must be an MP4")
    scene = options.get("scene", "closing")
    if scene not in SCENE_INDEX:
        raise ValueError("scene must be 'opening' or 'closing'")
    readiness = health()
    if not readiness["ok"]:
        raise RuntimeError(readiness["detail"])

    work.mkdir(parents=True, exist_ok=True)
    lock_path = work / ".render.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        key = {
            "generated_sha256": _digest(generated),
            "scene": scene,
            "base_sha256": {name: _digest(path) for name, path in BASE_SHOTS.items()},
            "hypit_version": readiness["hypit_version"],
        }
        receipt_path = work / "render-receipt.json"
        if receipt_path.is_file():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            output = Path(receipt["final"]["path"])
            if receipt.get("content_key") != key:
                raise RuntimeError("render work directory belongs to different inputs")
            recorded_source = (
                receipt.get("generated_binding", {}).get("generated", {}).get("sha256")
            )
            selected_shot = receipt.get("hypit", {}).get("selected_shot", {})
            if (
                recorded_source != key["generated_sha256"]
                or selected_shot.get("source_sha256")
                != receipt.get("generated_binding", {}).get("bound", {}).get("sha256")
                or selected_shot.get("timeline_start_seconds") != SCENE_INDEX[scene] * 6
                or not receipt.get("quality_checks", {}).get(
                    "selected_shot_matches_generated"
                )
            ):
                raise RuntimeError("completed receipt does not prove the current generated shot")
            if not output.is_file() or _digest(output) != receipt["final"]["sha256"]:
                raise RuntimeError("completed Hypit output changed after it was recorded")
            _emit(
                emit,
                "complete",
                "复用已完成的 Hypit 成片",
                output=str(output),
                cached=True,
            )
            return output

        _emit(emit, "render", "绑定新镜头并保留原镜头声音", scene=scene)
        bound, binding = _bind_original_audio(work, generated, scene)
        clips = [BASE_SHOTS["opening"], BASE_SHOTS["insert"], BASE_SHOTS["closing"]]
        clips[SCENE_INDEX[scene]] = bound
        attempt_id, output_dir, previous_attempts = _new_attempt(work)
        if previous_attempts:
            _emit(
                emit,
                "render",
                "保留之前的 Hypit 构建证据，并在新 attempt 中重试",
                previous_attempts=previous_attempts,
                attempt_id=attempt_id,
            )

        _emit(
            emit,
            "render",
            "Hypit 正在解析镜头、标准化媒体并合成",
            attempt_id=attempt_id,
        )
        command = [
            sys.executable,
            str(COMPOSE),
            *(str(path) for path in clips),
            "--output-dir",
            str(output_dir),
            "--title",
            f"H3 live studio - replace {scene}",
            "--width",
            "768",
            "--height",
            "432",
            "--fps",
            "24",
            "--timeout",
            str(int(options.get("render_timeout", 600))),
            "--hypit",
            str(HYPIT),
            "--ffmpeg",
            str(FFMPEG),
            "--ffprobe",
            str(FFPROBE),
        ]
        chrome = _chrome()
        if chrome:
            command.extend(("--chrome", str(chrome)))
        started_at = datetime.now(UTC).isoformat(timespec="milliseconds")
        started = time.perf_counter()
        run = subprocess.run(
            command,
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
            timeout=int(options.get("render_timeout", 600)) + 120,
        )
        if run.returncode:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "adapter.stderr.log").write_text(run.stderr, encoding="utf-8")
            raise RuntimeError(f"Hypit render failed: {(run.stderr or run.stdout).strip()}")
        compose_receipt = json.loads((output_dir / "receipt.json").read_text(encoding="utf-8"))
        final = output_dir / "final.mp4"
        info = _probe(final)
        if (
            info["frames"] != 432
            or info["fps"] != "24/1"
            or (info["width"], info["height"]) != (768, 432)
            or info["audio"] is None
        ):
            raise RuntimeError(f"Hypit returned an invalid final media shape: {info}")
        if compose_receipt.get("hypit_provider_requests") != 0:
            raise RuntimeError("local composition unexpectedly contacted a Hypit provider")
        expected_shot_hashes = [_digest(path) for path in clips]
        actual_shots = compose_receipt.get("shots", [])
        if len(actual_shots) != len(expected_shot_hashes) or [
            shot.get("sha256") for shot in actual_shots
        ] != expected_shot_hashes:
            raise RuntimeError("Hypit receipt does not match the requested three-shot inputs")
        selected_shot = actual_shots[SCENE_INDEX[scene]]
        expected_start = SCENE_INDEX[scene] * 6
        selected_shot_matches = (
            selected_shot.get("sha256") == binding["bound"]["sha256"]
            and selected_shot.get("timeline_start_s") == expected_start
            and selected_shot.get("frames") == 144
        )
        if not selected_shot_matches:
            raise RuntimeError("Hypit did not place the generated shot in the requested scene")
        all_audio_checks_passed = all(
            shot.get("audio_check", {}).get("matched") is True for shot in actual_shots
        )
        if not all_audio_checks_passed:
            raise RuntimeError("Hypit audio verification failed for one or more scenes")
        final_rgb_hash = _raw_hash(final, "video")
        final_pcm_hash = _raw_hash(final, "audio")
        visual_check = _visual_match(generated, final, expected_start)
        if not visual_check["matched"]:
            raise RuntimeError(
                "rendered scene does not visually match the current generated shot "
                f"({visual_check['average_psnr_db']:.2f} dB)"
            )
        receipt = {
            "schema_version": 1,
            "started_at": started_at,
            "completed_at": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "attempt": {
                "id": attempt_id,
                "directory": str(output_dir),
                "preserved_previous_attempts": previous_attempts,
            },
            "content_key": key,
            "scene": scene,
            "generated_binding": binding,
            "hypit": {
                "tool_version": compose_receipt["tool_version"],
                "build_id": compose_receipt["build_id"],
                "planned_local_operations": compose_receipt["planned_local_operations"],
                "hypit_provider_requests": compose_receipt["hypit_provider_requests"],
                "hypit_h3_calls": compose_receipt["hypit_h3_calls"],
                "timings_s": compose_receipt["timings_s"],
                "selected_shot": {
                    "scene": scene,
                    "source_path": selected_shot["path"],
                    "source_sha256": selected_shot["sha256"],
                    "timeline_start_seconds": selected_shot["timeline_start_s"],
                    "frames": selected_shot["frames"],
                },
            },
            "final": {
                **info,
                "decoded_rgb_sha256": final_rgb_hash,
                "decoded_pcm_sha256": final_pcm_hash,
            },
            "quality_checks": {
                "selected_shot_matches_generated": selected_shot_matches,
                "rendered_scene_visual_match": visual_check,
                "all_three_inputs_match_hypit_receipt": True,
                "archived_scene_audio_preserved_exactly": binding[
                    "audio_preserved_exactly"
                ],
                "all_hypit_audio_checks_passed": all_audio_checks_passed,
                "final_shape_is_18s_24fps_768x432": True,
                "provider_requests_are_zero": True,
            },
            "wall_seconds": round(time.perf_counter() - started, 3),
        }
        _write_json(receipt_path, receipt)
        _emit(
            emit,
            "complete",
            "Hypit 成片已导出并完成音画检查",
            output=str(final),
            build_id=compose_receipt["build_id"],
            frames=432,
            cached=False,
        )
        return final


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generated", nargs="?", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--scene", choices=sorted(SCENE_INDEX), default="closing")
    parser.add_argument("--health", action="store_true")
    args = parser.parse_args()
    if args.health:
        print(json.dumps(health(), ensure_ascii=False, indent=2))
    elif args.generated and args.work:
        result = render(
            args.work,
            args.generated,
            {"scene": args.scene},
            lambda stage, message, **fields: print(
                json.dumps({"stage": stage, "message": message, **fields}, ensure_ascii=False)
            ),
        )
        print(result)
    else:
        parser.error("provide --health, or both GENERATED and --work")

"""Measure full and shot-only Hypit rendering of a real live replacement."""

import argparse
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
ROOT = BENCH.parent
sys.path.insert(0, str(ROOT / "h3-live-studio"))
from engine import render


def load_isolation_helpers():
    path = BENCH / "hypit-component-pilot/segment-isolation/run.py"
    spec = importlib.util.spec_from_file_location("isolation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hard = load_isolation_helpers()
FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


def native(folder, shots):
    folder.mkdir()
    shim = folder / "ffmpeg-tap"
    script = BENCH / "hypit-component-pilot/segment-isolation/tap.py"
    shim.write_text(f"#!{sys.executable}\n" + script.read_text())
    shim.chmod(0o755)
    hard.text_json(
        folder / "tap-config.json", {"capture": str(folder), "ffmpeg": FFMPEG}
    )
    args = [
        sys.executable,
        BENCH / "compose.py",
        *shots,
        "--output-dir",
        folder / "native",
        "--title",
        "Online shot replacement",
        "--hypit",
        render.HYPIT,
        "--ffmpeg",
        shim,
        "--ffprobe",
        FFPROBE,
    ]
    chrome = render._chrome()
    if chrome:
        args.extend(["--chrome", chrome])
    start = time.perf_counter()
    result = hard.run(args, capture_output=True)
    elapsed = time.perf_counter() - start
    (folder / "compose.log").write_bytes(result.stdout)
    receipt = json.loads((folder / "native/receipt.json").read_text())
    assert receipt["hypit_h3_calls"] == receipt["hypit_provider_requests"] == 0
    return receipt, elapsed


def pieces(folder):
    shots = hard.split_pngs(folder)
    argv = json.loads((folder / "native-encode-argv.json").read_text())
    outputs = [folder / f"video-{i}.mp4" for i in range(3)]
    for source, output in zip(shots, outputs, strict=True):
        hard.encode(FFMPEG, argv, source, output, count=144)
    return outputs


def join(work, label, segments, audio):
    manifest = work / f"{label}.ffconcat"
    manifest.write_text(
        "".join(f"file '{file.relative_to(work)}'\n" for file in segments)
    )
    out = work / f"{label}.mp4"
    hard.run(
        [
            FFMPEG,
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "1",
            "-i",
            manifest,
            "-i",
            audio,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map_metadata",
            "-1",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            out,
        ]
    )
    return out


def experiment(work, out, job):
    work.mkdir(parents=True, exist_ok=False)
    out.mkdir(parents=True, exist_ok=True)
    src = list(render.BASE_SHOTS.values())
    job_path = ROOT / "h3-live-studio/.runtime/jobs" / job
    input_receipt = json.loads((job_path / "render-receipt.json").read_text())
    live_shot = job_path / "generated-with-original-audio.mp4"
    assert input_receipt["scene"] == "closing"
    assert hard.sha(live_shot) == input_receipt["generated_binding"]["bound"]["sha256"]
    assert input_receipt["generated_binding"]["audio_preserved_exactly"]
    groups = [("master", src), ("full", [*src[:2], live_shot]), ("shot", [live_shot])]
    receipts = {}
    for label, sources in groups:
        receipt, elapsed = native(work / label, sources)
        receipts[label] = {"receipt": receipt, "elapsed": elapsed}
        print(label, receipt["build_id"], round(elapsed, 3), flush=True)
    films = {label: work / label / "native/final.mp4" for label, _ in groups}
    browser = {
        label: hard.frame_hashes(FFMPEG, work / label / "browser.pngstream", True)
        for label in ("master", "full")
    }
    master_parts, full_parts = [pieces(work / label) for label in ("master", "full")]
    timeline_audio = films["master"]
    t = time.perf_counter()
    reduced = join(
        work, "shot-only-reuse", [*master_parts[:2], films["shot"]], timeline_audio
    )
    join_s = time.perf_counter() - t
    full = join(work, "all-segments", full_parts, films["full"])
    base = join(work, "master-segments", master_parts, timeline_audio)
    movie = {
        **{k: films[k] for k in ("master", "full")},
        "reuse": reduced,
        "segmented": full,
    }
    audio = {name: hard.audio_hash(FFMPEG, file) for name, file in movie.items()}
    decode = {name: hard.frame_hashes(FFMPEG, file) for name, file in movie.items()}
    scores = {
        "png_master_vs_replacement": hard.ranges(browser["master"], browser["full"]),
        "native_master_vs_replacement": hard.ranges(decode["master"], decode["full"]),
        "reused_vs_full_segmented": hard.ranges(decode["segmented"], decode["reuse"]),
        "segmented_master_vs_replacement": hard.ranges(
            hard.frame_hashes(FFMPEG, base), decode["reuse"]
        ),
    }
    q = {
        "all_frames_reused_vs_full": decode["reuse"] == decode["segmented"],
        "both_original_shots_exact": scores["segmented_master_vs_replacement"][
            "identical_frames_by_shot"
        ][:2]
        == [144, 144],
        "audio_matches_master": len({a["sha256"] for a in audio.values()}) == 1,
        "mp4_byte_exact": hard.sha(reduced) == hard.sha(full),
    }
    data = {
        "job": job,
        "scores": scores,
        "checks": q,
        "native": receipts,
        "audio": audio,
        "reuse_mp4_sha256": hard.sha(reduced),
        "reference_mp4_sha256": hard.sha(full),
        "reuse_output_geometry": hard.validate_av(FFPROBE, reduced),
        "remux_seconds": join_s,
        "live_provider_calls_this_experiment": 0,
    }
    hard.text_json(out / "receipt.json", data)
    shutil.copyfile(reduced, out / reduced.name)
    shutil.copyfile(full, out / full.name)
    print(
        json.dumps(
            {
                "checks": q,
                "scores": {k: v["identical_frames_by_shot"] for k, v in scores.items()},
                "remux": join_s,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("work", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    experiment(args.work.resolve(), args.out.resolve(), args.job)

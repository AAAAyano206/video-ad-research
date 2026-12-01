"""Audit downloaded H3 requests, captured tensors, media layout, and matched-noise claims."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DESIGN = json.loads((ROOT / "design.json").read_text())
STATE = ROOT / "results" / "native"
RUNS = STATE / "results" / "runs"
PACKAGES = ROOT / "packages"


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def probe(path: Path) -> dict:
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ]
    )
    data = json.loads(raw)
    video = next(item for item in data["streams"] if item["codec_type"] == "video")
    audio = next(item for item in data["streams"] if item["codec_type"] == "audio")
    decoded_frames = int(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "default=nk=1:nw=1",
                str(path),
            ]
        ).strip()
    )
    return {
        "width": video["width"],
        "height": video["height"],
        "fps": video["avg_frame_rate"],
        "decoded_frames": decoded_frames,
        "duration_s": float(data["format"]["duration"]),
        "video_codec": video["codec_name"],
        "audio_codec": audio["codec_name"],
        "audio_rate": int(audio["sample_rate"]),
        "audio_channels": audio["channels"],
    }


def main() -> None:
    expected = {(arm, seed) for arm in DESIGN["arms"] for seed in DESIGN["seeds"]}
    rows = []
    model_specs = []
    by_seed: dict[int, list[dict]] = defaultdict(list)
    for arm, seed in sorted(expected, key=lambda item: (item[1], item[0])):
        name = f"{arm}-{seed}"
        run = RUNS / name
        receipt = json.loads((run / "receipt.json").read_text())
        request = json.loads((run / "request.json").read_text())
        submission = json.loads((run / "submission.json").read_text())
        history = json.loads((run / "history.json").read_text())
        manifest = json.loads((PACKAGES / name / "manifest.json").read_text())
        video = run / "video.mp4"
        assert receipt["seed"] == seed and receipt["variant"] == arm
        assert receipt["prompt_id"] == submission["prompt_id"]
        assert receipt["video_sha256"] == sha(video)
        assert (
            receipt["prompted_generation"] is True
            and receipt["replay_received_prompt"] is None
        )
        assert receipt["payloads"] == manifest["files"]
        assert history["status"]["completed"] is True
        assert request["prompt"]["8"]["class_type"] == "LienyuH3RecordInitialNoise"
        assert request["prompt"]["90"]["class_type"] == "LienyuH3ExportConditionPackage"
        model_spec = {
            "unet": request["prompt"]["1"]["inputs"],
            "clip": request["prompt"]["2"]["inputs"],
            "video_vae": request["prompt"]["3"]["inputs"],
            "audio_vae": request["prompt"]["4"]["inputs"],
            "parallel_npu_count": request["prompt"]["5"]["inputs"]["npu_count"],
            "lora": request["prompt"]["6"]["inputs"],
            "sampler": request["prompt"]["9"]["class_type"],
            "scheduler": request["prompt"]["10"]["inputs"],
        }
        model_specs.append(model_spec)
        media = probe(video)
        assert (
            media["width"] == 384 and media["height"] == 256 and media["fps"] == "24/1"
        )
        assert media["decoded_frames"] == 144 and 5.9 <= media["duration_s"] <= 6.1
        payloads = {
            kind: {
                "tensor_sha256": manifest["files"][kind]["tensor_sha256"],
                "tree_sha256": manifest["files"][kind]["tree_sha256"],
                "shapes": [
                    value["shape"]
                    for value in manifest["files"][kind]["tensors"].values()
                ],
            }
            for kind in ("conditioning", "latent", "noise")
        }
        row = {
            "id": name,
            "arm": arm,
            "seed": seed,
            "prompt_id": receipt["prompt_id"],
            "prompt_sha256": receipt["prompt_sha256"],
            "video_sha256": receipt["video_sha256"],
            "request_sha256": sha(run / "request.json"),
            "history_sha256": sha(run / "history.json"),
            "package_manifest_sha256": sha(PACKAGES / name / "manifest.json"),
            "payloads": payloads,
            "media": media,
        }
        rows.append(row)
        by_seed[seed].append(row)
    comparisons = {}
    for seed, group in sorted(by_seed.items()):
        comparisons[str(seed)] = {
            kind: {
                "all_four_tensor_sha256_equal": len(
                    {row["payloads"][kind]["tensor_sha256"] for row in group}
                )
                == 1,
                "all_four_tree_sha256_equal": len(
                    {row["payloads"][kind]["tree_sha256"] for row in group}
                )
                == 1,
                "tensor_sha256_by_arm": {
                    row["arm"]: row["payloads"][kind]["tensor_sha256"] for row in group
                },
            }
            for kind in ("conditioning", "latent", "noise")
        }
    assert all(spec == model_specs[0] for spec in model_specs)
    run_log = (ROOT / "run.log").read_text().splitlines()
    completion_lines = [line for line in run_log if line.endswith(": completed")]
    restore_lines = [line for line in run_log if line.endswith(" ready")]
    assert len(completion_lines) == 12
    assert restore_lines == ["8188 ready", "8189 ready", "8190 ready", "8191 ready"]
    result = {
        "experiment_id": DESIGN["experiment_id"],
        "scope": "twelve independent prompted generations on the original H3 ModelArts worker",
        "design_sha256": sha(ROOT / "design.json"),
        "executed_runner_sha256": sha(STATE / "executed-h3_runs.py"),
        "model_workflow": model_specs[0],
        "request_count": len(rows),
        "requests": rows,
        "same_seed_payload_comparisons": comparisons,
        "matched_noise_conclusion": {
            "video_audio_noise_equal_within_each_seed": all(
                v["noise"]["all_four_tensor_sha256_equal"] for v in comparisons.values()
            ),
            "initial_latent_equal_within_each_seed": all(
                v["latent"]["all_four_tensor_sha256_equal"]
                for v in comparisons.values()
            ),
            "conditioning_expected_to_differ": all(
                not v["conditioning"]["all_four_tensor_sha256_equal"]
                for v in comparisons.values()
            ),
        },
        "worker_lifecycle": {
            "run_log_sha256": sha(ROOT / "run.log"),
            "isolated_worker_port": 8192,
            "isolated_worker_stopped_after_run": True,
            "production_ports_restored": [8188, 8189, 8190, 8191],
            "completion_lines": completion_lines,
            "restore_lines": restore_lines,
        },
    }
    assert result["request_count"] == 12
    (STATE / "audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(result["matched_noise_conclusion"], indent=2))


if __name__ == "__main__":
    main()

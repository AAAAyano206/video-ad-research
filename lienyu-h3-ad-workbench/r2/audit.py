"""Verify physical controls, captured metrics, and the ordered validation gate."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode_hash(ffmpeg, clip, stream):
    codec = ["-vcodec", "rawvideo", "-pix_fmt", "rgb24"] if stream == "v" else ["-acodec", "pcm_s16le"]
    return subprocess.check_output([ffmpeg, "-nostdin", "-v", "error", "-i", str(clip),
                                    "-map", f"0:{stream}:0", *codec, "-f", "hash", "-hash", "sha256", "-"],
                                   text=True).strip()


def audit(ffmpeg):
    private = read(RESULTS / "review" / "group-key.json")["cases"]
    groups = read(RESULTS / "review" / "report.json")
    freeze = read(RESULTS / "source-annotation-freeze.json")
    assert len(private) == 9
    assert groups["unresolved_fields"] == 0
    assert all(group["n"] == 9 for group in groups["groups"].values())
    assert all(freeze[key] == sha(ROOT / file) for key, file in (
        ("backend", "masks.py"), ("render", "paint_v2.py"), ("experiment", "experiment.json")))
    records = {}
    for row in private.values():
        name = row["case"]
        matte = ROOT / "annotations" / f"{name}.json"
        assert sha(matte) == freeze["annotations"][name]
        expected = ("base", "replay", "target", "random", "automatic", "annotated", "annotated-random")
        paths = {role: RESULTS / "runs" / f"{name}--{role}" for role in expected}
        receipts = {role: read(path / "receipt.json") for role, path in paths.items()}
        for role, rec in receipts.items():
            assert sha(paths[role] / "video.mp4") == rec["video_sha256"]
        audio = decode_hash(ffmpeg, paths["base"] / "video.mp4", "a")
        source_video = decode_hash(ffmpeg, paths["base"] / "video.mp4", "v")
        assert source_video == decode_hash(ffmpeg, paths["replay"] / "video.mp4", "v")
        for role in ("replay", "target", "random"):
            req = read(paths[role] / "request.json")["prompt"]
            assert not any("prompt" in r["inputs"] or "TextEncode" in r["class_type"] for r in req.values())
            assert receipts[role]["replay_received_prompt"] is False
            for f in ("noise", "latent"):
                assert receipts[role]["payloads"][f] == receipts["base"]["payloads"][f]
        assert audio == decode_hash(ffmpeg, paths["replay"] / "video.mp4", "a")
        goal, random = [receipts[role]["conditioning_edit"]["actual_change_l2"] for role in ("target", "random")]
        delta = abs(goal - random) / goal
        assert delta < .001
        for role in ("automatic", "annotated", "annotated-random"):
            rec = receipts[role]
            assert rec["source_audio_preserved"] and rec["off_mask_pixels_exact_before_encode"]
            assert rec["protected_pixels_exact_before_encode"] and rec["added_h3_calls"] == 0
            assert sha(paths[role] / "masks.npz") == rec["mask_sha256"]
            assert rec["source_sha256"] == receipts["base"]["video_sha256"]
            assert decode_hash(ffmpeg, paths[role] / "video.mp4", "a") == audio
            assert rec["source_audio_hashes"] == receipts["annotated"]["source_audio_hashes"]
        assert receipts["annotated"]["source_annotations_sha256"] == freeze["annotations"][name]
        assert receipts["annotated"]["mask_sha256"] == receipts["annotated-random"]["mask_sha256"]
        records[name] = {"original_prompt_absent": True, "exact_replay": True,
                         "noise_and_latent_match": True, "matched_vector_norm_relative_error": delta,
                         "source_parts_audio_exact": True,
                         "protected_and_off_mask_pre_encode_exact": True}
    strict = groups["groups"]["annotated"]["strict"]
    target = read(ROOT / "experiment.json")["acceptance"]["holdout_strict_at_least"]
    result = {"physical_controls": records, "annotation_assisted_strict_passes": strict,
              "automatic_strict_passes": groups["groups"]["automatic"]["strict"],
              "holdout_count": len(records), "minimum_required_passes": target}
    (RESULTS / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "physical_controls"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    audit(args.ffmpeg)

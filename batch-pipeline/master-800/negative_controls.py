"""Verify the checks reject independently switched city captions and audio."""
from pathlib import Path
import tempfile

from run import FF, HERE, frame_hashes, pcm_hash, run, save_json


def main():
    directory = HERE / "exports"
    base = directory / "wide-18-slope-t1-c1-a1.mp4"
    wrong_city = directory / "wide-18-slope-t1-c2-a1.mp4"
    reference = frame_hashes(base)
    reference_audio = pcm_hash(base)
    other_city = frame_hashes(wrong_city)
    wrong_city_frames = [i for i, (a, b) in enumerate(zip(reference, other_city)) if a != b]
    with tempfile.TemporaryDirectory() as root:
        audio_file = Path(root) / "low-audio.mp4"
        run(FF + ["-i", base, "-map", "0:v", "-c:v", "copy", "-map", "0:a", "-af", "volume=0.30",
                  "-c:a", "aac", "-b:a", "160k", audio_file])
        wrong_audio_frames = frame_hashes(audio_file)
        wrong_audio_pcm = pcm_hash(audio_file)
    each = {
        "city_slot_switched": {
            "expected_file": base.name, "supplied_file": wrong_city.name,
            "mismatched_frames": len(wrong_city_frames), "expected_interval_zero_based": [144,287],
            "all_and_only_mid_frames_differ": wrong_city_frames == list(range(144,288)),
            "audio_unchanged": pcm_hash(wrong_city) == reference_audio,
        },
        "audio_volume_reduced_to_30pct": {
            "base_file": base.name, "all_frames_unchanged": reference == wrong_audio_frames,
            "pcm_change_detected": reference_audio != wrong_audio_pcm,
        },
    }
    save_json(HERE/"results/negative-controls.json", each)
    for field in (each["city_slot_switched"]["all_and_only_mid_frames_differ"],
                  each["city_slot_switched"]["audio_unchanged"],
                  each["audio_volume_reduced_to_30pct"]["all_frames_unchanged"],
                  each["audio_volume_reduced_to_30pct"]["pcm_change_detected"]):
        if not field:
            raise SystemExit("Negative control diverged: read the receipt.")


if __name__ == "__main__":
    main()

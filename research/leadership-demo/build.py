"""Build the self-contained paint showcase from verified research artifacts."""
from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfile
from struct import unpack
import subprocess
import tempfile
import zipfile

from cost_view import render_cost


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / ".runtime"
WHEEL = HERE.parent / "replacement-wheel" / "evidence"
WHEEL_RUN = RUNTIME / "replacement-wheel" / "refined"
PAINT = HERE.parent / "paint-grid" / "evidence"
PAINT_RUN = RUNTIME / "paint-grid" / "final-grid"
AUDIT_PATH = HERE.parent / "cost-audit" / "metrics.json"
DIRECT_PATH = HERE.parent / "fresh100" / "inputs" / "receipt-summary.json"
SHOWCASE_LIGHT = "amber"
REFERENCE_JOB = "scene-only-shooting-brake"
REFERENCE_FOLDERS = (
    HERE.parent / "h3-reference-stills" / "evidence" / REFERENCE_JOB,
    RUNTIME / "h3-reference-stills" / REFERENCE_JOB,
)
PACKAGE_NAME = "汽车广告-领导演示"
UI_FILES = ("style.css", "demo.js")
COST_SLOT = "<!-- PAINT_COST_DATA -->"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def check_digest(path: Path, expected: str) -> None:
    with path.open("rb") as file:
        actual = file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Artifact digest does not match the selected evidence: {path}")


def stage(path: Path, dest: Path, expected: str | None = None) -> None:
    if expected is not None:
        check_digest(path, expected)
    copyfile(path, dest)
    if expected is not None:
        check_digest(dest, expected)


def probe(path: Path, size: tuple[int, int]) -> None:
    info = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path),
    ], timeout=20, text=True)
    result = json.loads(info)
    picture = next(row for row in result["streams"] if row["codec_type"] == "video")
    sound = next((row for row in result["streams"] if row["codec_type"] == "audio"), None)
    if ((picture["width"], picture["height"]) != size or picture["avg_frame_rate"] != "24/1"
            or int(picture["nb_frames"]) != 144 or picture["codec_name"] != "h264"
            or not sound or abs(float(result["format"]["duration"]) - 6) > .05):
        raise ValueError(f"Unexpected deliverable media clock, audio, or codec: {path}")


def poster(source: Path, target: Path, seconds: float) -> None:
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-y", "-ss", f"{seconds:.4f}", "-i", str(source),
        "-map", "0:v:0", "-frames:v", "1", "-threads", "1", "-q:v", "2", str(target),
    ], check=True, timeout=25)


def wheel_snapshot(out: Path) -> dict:
    evidence = load(WHEEL / "summary.json")
    guide = load(WHEEL_RUN / "guide.json")
    assets = {
        "source-master.mp4": "source-master.mp4", "comparison-master.mp4": "wheel-master.mp4",
        "wheel-replacement.mp4": "wheel-replacement.mp4", "same-time-wheel.jpg": "wheel-comparison.jpg",
        "wheel-motion.jpg": "wheel-motion.jpg", "geometry-audit.jpg": "wheel-track.jpg", "road-motion.jpg": "wheel-phase.jpg",
    }
    for source, dest in assets.items():
        stage(WHEEL / source, out / dest, evidence["output_sha256"][source])
    stage(WHEEL / "summary.json", out / "wheel-receipt.json")
    stage(WHEEL_RUN / "native.json", out / "wheel-native.json")
    stage(WHEEL_RUN / "delivery" / "delivery.json", out / "wheel-delivery.json")
    delivery = load(out / "wheel-delivery.json")
    if delivery["variant"]["file_sha256"] != evidence["output_sha256"]["wheel-replacement.mp4"]:
        raise ValueError("The local Hypit receipt does not match the released wheel sample.")
    check_digest(WHEEL_RUN / "guide.mp4", guide["guide_sha256"])
    poster(WHEEL_RUN / "guide.mp4", out / "wheel-guide.jpg", 134 / 24)
    poster(out / "wheel-master.mp4", out / "master-poster.jpg", 134 / 24)
    poster(out / "wheel-replacement.mp4", out / "wheel-variant-poster.jpg", 134 / 24)
    for name, size in (("source-master.mp4", (384, 256)), ("wheel-master.mp4", (576, 384)), ("wheel-replacement.mp4", (576, 384))):
        probe(out / name, size)
    return {
        "原母版 SHA-256": evidence["original_master_sha256"],
        "实际成片 SHA-256": evidence["output_sha256"]["wheel-replacement.mp4"],
        "轮面目标引导 SHA-256": guide["guide_sha256"],
        "ModelArts 原 H3 VAE 作业": {phase: {name: {"工位": row["worker"], "秒": row["seconds"]}
            for name, row in jobs.items()} for phase, jobs in evidence["actual_encode_and_decode_evidence"].items()},
        "隔离权重": {"位置": evidence["weight_intervention"]["projection"], "秩": evidence["weight_intervention"]["rank"],
                  "留出误差": [evidence["weight_intervention"][key] for key in ("heldout_activation_rmse_before", "heldout_activation_rmse_after")]},
        "Hypit 实际构建": [{"作业": row["build_id"], "秒": row["build_wall_s"], "本地操作数": row["local_operations"]}
                            for row in evidence["actual_hypit_builds"]],
        "本次新增文生视频调用数": evidence["actual_totals"]["new_text_to_video_calls"],
        "最终八项检查通过": evidence["all_eight_final_checks_pass"],
    }


def paint_snapshot(out: Path, evidence: dict, run: dict, stress: dict) -> tuple[dict, list[dict]]:
    if evidence["genuine_hypit_variants"] != 100 or run["variant_count"] != 100:
        raise ValueError("The comparison must use the selected 100 actual painted deliveries.")
    delivery = PAINT_RUN / "delivery"
    stage(delivery / "master.mp4", out / "paint-master.mp4", run["master"]["file_sha256"])
    probe(out / "paint-master.mp4", (576, 384))
    stage(PAINT / "final-558.jpg", out / "paint-grid.jpg")
    stage(PAINT / "final-summary.json", out / "paint-receipt.json")
    selected = {row["order_id"]: row for row in evidence["selected_files"]}
    matching = [row for row in run["variants"] if row["order"]["light_id"] == SHOWCASE_LIGHT]
    if len({row["order"]["paint_id"] for row in matching}) != 10 or any(
        not stress["variants"][row["id"]]["automatic_screen_pass"] for row in matching
    ):
        raise ValueError("The showcase requires all ten verified colors under a single light treatment.")
    clips = []
    for row in matching:
        variant = row["id"]
        checksum = selected[variant]["mp4_sha256"]
        if checksum != row["file_sha256"]:
            raise ValueError(f"Selection and delivery disagree for {variant}")
        clip, frame = f"paint-{variant}.mp4", f"paint-{variant}.jpg"
        stage(delivery / "variants" / f"{variant}.mp4", out / clip, checksum)
        probe(out / clip, (576, 384))
        poster(out / clip, out / frame, 134 / 24)
        description = row["order"]
        clips.append({"id": variant, "file": clip, "poster": frame, "title": description["paint_zh"]})
    return ({
        "原母版 SHA-256": evidence["master_sha256"],
        "实际成片数量": evidence["genuine_hypit_variants"],
        "主技术验收通过数": evidence["primary_automatic_qualification"],
        "更严格颜色压测通过数": evidence["additional_color_stress_pass_under_red_calibration"],
        "Hypit 本地操作数": evidence["local_hypit_operations"],
        "本次新增文生视频调用数": evidence["new_text_to_video_calls"],
        "同一光色的代表样片 SHA-256": {clip["id"]: selected[clip["id"]]["mp4_sha256"] for clip in clips},
    }, clips)


def reference_snapshot(out: Path, master_sha: str) -> dict | None:
    required = ("receipt.json", "source-f134.png", "reference.png")
    folder = next((path for path in REFERENCE_FOLDERS if all((path / file).is_file() for file in required)), None)
    if folder is None:
        return None
    receipt = load(folder / "receipt.json")
    if (receipt["master_sha256"] != master_sha or receipt["anchor_frame"] != 134
            or receipt["provider"] != "ModelArts" or not receipt["completed"]
            or receipt["model"] != "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
            or (receipt["width"], receipt["height"], receipt["steps"], receipt["decoded_output"]) != (384, 256, 4, "png")
            or receipt["output_sha256"] != receipt["reference_png_sha256"]):
        raise ValueError("The optional reference does not match the selected original H3 job.")
    files = {"source": "h3-example-master.png", "reference": "h3-example-reference.png"}
    for kind, original, field in (("source", "source-f134.png", "source_frame_sha256"),
                                  ("reference", "reference.png", "reference_png_sha256")):
        path = folder / original
        with path.open("rb") as stream:
            header = stream.read(24)
        if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or unpack(">II", header[16:]) != (384, 256):
            raise ValueError(f"Reference PNG dimensions do not match the H3 output record: {path}")
        stage(path, out / files[kind], receipt[field])
    stage(folder / "receipt.json", out / "h3-example-receipt.json")
    return {"files": files, "elapsed": receipt["local_transfer_wall_seconds"]}


def build(destination: Path, cost_path: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="build-", dir=destination) as work:
        package = Path(work) / PACKAGE_NAME
        assets = package / "assets"
        assets.mkdir(parents=True)
        for file in UI_FILES:
            copyfile(HERE / file, package / file)
        evidence = load(PAINT / "final-summary.json")
        audit = load(cost_path)
        paths = {"delivery/delivery.json": "hypit", "decoded/receipts.json": "paint", "quality-color-stress.json": None}
        for file, audit_key in paths.items():
            expected = evidence["proof_sha256"][file]
            check_digest(PAINT_RUN / file, expected)
            if audit_key and audit["inputs"][audit_key]["sha256"] != expected:
                raise ValueError(f"The cost audit belongs to a different batch: {file}")
        check_digest(DIRECT_PATH, audit["inputs"]["direct"]["sha256"])
        delivery = load(PAINT_RUN / "delivery/delivery.json")
        decode = load(PAINT_RUN / "decoded/receipts.json")
        stress = load(PAINT_RUN / "quality-color-stress.json")
        stage(cost_path, assets / "paint-cost.json")
        markup = (HERE / "index.html").read_text(encoding="utf-8")
        if markup.count(COST_SLOT) != 1:
            raise ValueError("The showcase must include exactly one slot for the audited paint timings.")
        (package / "index.html").write_text(
            markup.replace(COST_SLOT, render_cost(audit, delivery, decode, load(DIRECT_PATH))), encoding="utf-8"
        )
        wheel = wheel_snapshot(assets)
        paint, clips = paint_snapshot(assets, evidence, delivery, stress)
        if wheel["原母版 SHA-256"] != paint["原母版 SHA-256"]:
            raise ValueError("Wheel and paint are not derived from the same frozen H3 master.")
        data = {"receipts": {"wheel": wheel, "paint": paint}, "paints": clips}
        reference = reference_snapshot(assets, wheel["原母版 SHA-256"])
        if reference:
            data["reference"] = reference
        (package / "snapshot.js").write_text("window.DEMO_SNAPSHOT = " + json.dumps(data, ensure_ascii=False, indent=2) + ";\n", encoding="utf-8")
        with zipfile.ZipFile(Path(work) / f"{PACKAGE_NAME}.zip", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
            for file in sorted(package.rglob("*")):
                if file.is_file():
                    archive.write(file, file.relative_to(work))
        with zipfile.ZipFile(Path(work) / f"{PACKAGE_NAME}.zip") as archive:
            corrupted_file = archive.testzip()
            if corrupted_file:
                raise ValueError(f"Archive failed self-test: {corrupted_file}")
        previous = Path(work) / "previous"
        current = destination / PACKAGE_NAME
        if current.exists():
            current.replace(previous)
        try:
            package.replace(current)
        except OSError:
            if previous.exists():
                previous.replace(current)
            raise
        Path(work, f"{PACKAGE_NAME}.zip").replace(destination / f"{PACKAGE_NAME}.zip")
    print(destination / PACKAGE_NAME / "index.html")
    print(destination / f"{PACKAGE_NAME}.zip")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=RUNTIME / "leadership-demo")
    cli.add_argument("--cost-json", type=Path, default=AUDIT_PATH, help="Final release cost audit used to render the timings.")
    args = cli.parse_args()
    build(args.output.resolve(), args.cost_json)

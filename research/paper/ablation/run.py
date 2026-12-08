"""Reproduce the paper's controlled micro-ablation using the private frozen archive."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import warnings

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
GRID = ROOT / "research/paint-grid"
ARCHIVE = ROOT / ".runtime/paint-grid/shared-v3"
DEFAULT_WORK = ROOT / ".runtime/paper-review/ablation"
ORDER_IDS = ("variant-001", "variant-075")
CRF = 8


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def initialize():
    sys.path.insert(0, str(GRID))
    render = load("paper_grid_render", GRID / "render.py")
    delivery = load("paper_grid_delivery", GRID / "delivery.py")
    quality = load("paper_grid_quality", GRID / "quality.py")
    cv2.setNumThreads(2)
    return render, delivery, quality


def read(path):
    return json.loads(path.read_text())


def require_hash(path, expected, render):
    actual = render.digest(path)
    if actual != expected:
        raise ValueError(f"Unexpected archived input fingerprint: {path.name}")
    return actual


def prepare(render, work):
    master, alpha, _, _, _, guard = render.setup_source()
    paint_gate = render.projected(alpha, 15)
    guard_gate = render.projected(guard, 7)
    proof = read(ARCHIVE / "basis.json")

    def basis(name):
        source = ARCHIVE / "basis" / name / "code.latent"
        require_hash(source, proof["encodes"][name]["output_sha256"], render)
        return render.latent(source)

    neutral = basis("neutral")
    colors = {name: basis(name) - neutral for name in render.PALETTE}
    layer = render.projection(render.FRESH)
    fitted, fit_proof = render.fit_projection(neutral, list(colors.values()), paint_gate, guard_gate, layer)
    original = read(ARCHIVE / "projection.json")
    if fit_proof["matrix_slice_sha256"] != original["matrix_slice_sha256"] or fit_proof["rank"] != original["rank"]:
        raise ValueError("The recomputed projection does not match the archived method.")
    weight, scale, patch, _, gate = fitted
    rows = {row["id"]: row for row in read(ARCHIVE / "orders.json")["orders"] if row["id"] in ORDER_IDS}
    interventions = {}
    for name, row in rows.items():
        light = row["light_id"]
        base = neutral if light == "neutral" else neutral + (basis(f"light-{light}") - neutral)
        gain = np.clip(render.PROFILES[light][3] ** .24, .94, 1.06)
        write = np.asarray(gain * paint_gate * colors[row["paint_id"]], dtype=np.float32)
        rank_three, equivalent_error = render.apply_projection(base, write, fitted)
        archived = ARCHIVE / "model" / name
        decoded = read(archived / "decode.json")
        require_hash(archived / "edited.latent", decoded["input_sha256"], render)
        require_hash(archived / "hero.mp4", decoded["output_sha256"], render)
        archive_error = float(np.max(np.abs(rank_three - render.latent(archived / "edited.latent"))))
        if archive_error > 3e-7:
            raise ValueError(f"{name} does not reproduce the archived rank-three input: {archive_error}.")
        x = np.moveaxis(write[0], 0, -1).reshape(-1, render.SHAPE[1]) * scale
        beta = float(np.linalg.norm(gate * (x @ patch.T)) / np.linalg.norm(gate * (x @ weight.T)))
        time_gate = gate.reshape((1, 1, *render.SHAPE[2:]))
        scalar = base + np.asarray(write * (1 - beta * time_gate), dtype=np.float32)
        no_correction = base + write
        for arm, values in (("no-compensation", no_correction), ("scalar", scalar)):
            folder = work / name / arm
            folder.mkdir(parents=True, exist_ok=True)
            render.save_latent(folder / "input.latent", values)
        interventions[name] = {
            "order":row, "scalar_beta": beta, "rank_three_archive_max_abs": archive_error,
            "equivalent_projection_max_abs": equivalent_error,
            "rank_three_input_sha256": decoded["input_sha256"],
            "rank_three_raw_sha256": decoded["output_sha256"],
            "rank_three_decoder_worker": decoded["worker"],
        }
    folder = work / "light-only"
    folder.mkdir(parents=True, exist_ok=True)
    render.save_latent(folder / "input.latent", neutral + (basis("light-bright") - neutral))
    render.dump(work / "prepared.json", {
        "basis_sha256": render.digest(ARCHIVE / "basis.json"),
        "original_source_sha256": render.digest(render.MASTER),
        "paint_mask_sha256": render.hashlib.sha256(alpha.tobytes()).hexdigest(),
        "shared_projection_fit": fit_proof, "orders":interventions,
    })
    return master, alpha, guard


def decode(render, work, worker, light_only):
    budget = render.stock_budget()
    snapshot = render.state(worker)
    minimum = budget["decode_required_free_bytes"]
    if snapshot["busy"] or len(snapshot["free"]) != 2 or min(snapshot["free"]) < minimum:
        raise RuntimeError("Cannot start bounded VAE work on the established research worker.")
    folders = [work / order / arm for order in ORDER_IDS for arm in ("no-compensation", "scalar")]
    if light_only:
        folders = [work / "light-only"]
    for folder in folders:
        decode_file, receipt = render.bounded_vae(
            "decode", folder / "input.latent", folder, worker, snapshot["pids"], budget,
        )
        if receipt["output_sha256"] != render.digest(decode_file):
            raise ArithmeticError("Received changed VAE output.")
        public = {k:receipt.get(k) for k in ("model", "worker", "input_sha256", "output_sha256",
                  "seconds", "cache_hit", "free_bytes_before_operation")}
        render.dump(folder / "bounded-receipt.json", public | {
            "required_free_bytes":minimum, "resident_process_identifiers_unchanged":True,
        })
        print(f"{folder.parent.name}/{folder.name} decoded in {receipt['seconds']:.2f} s", flush=True)


def clip_u8(values):
    return np.rint(np.clip(values, 0, 255)).astype(np.uint8)


def composite(render, work, master, alpha, guard):
    meta = read(work / "prepared.json")
    basis = read(ARCHIVE / "basis.json")
    neutral_path = ARCHIVE / "basis/neutral-decode/hero.mp4"
    if basis["neutral_decode"]["input_sha256"] != basis["encodes"]["neutral"]["output_sha256"]:
        raise ValueError("Neutral decode is from a different source latent.")
    require_hash(neutral_path, basis["neutral_decode"]["output_sha256"], render)
    neutral = render.high.read(neutral_path).astype(np.float32)
    flows = render.high.ResizedFlow(render.REF.flow_maps(render.REF.read_rgb(render.MASTER)))
    output = work / "pre-delivery"
    output.mkdir(exist_ok=True)
    staged = {}
    for key, values in meta["orders"].items():
        order = values["order"]
        light = order["light_id"]
        plate = np.stack([render.grade(frame, light, g) for frame, g in zip(master, guard, strict=True)])
        rgb_ref = ARCHIVE / "basis" / order["paint_id"] / "reference.mp4"
        require_hash(rgb_ref, basis["encodes"][order["paint_id"]]["input_sha256"], render)
        rgb = render.high.read(rgb_ref)
        diff = np.where(alpha[..., None] > 0, rgb.astype(np.float32) - master, 0)
        tracked = render.REF.stabilize_difference(diff, alpha, flows)
        gain = np.clip(render.PROFILES[light][3] ** .24, .94, 1.06)
        value = clip_u8(plate + gain * np.where(alpha[..., None] > 0, tracked, 0))
        staged[f"{key}-rgb"] = output / f"{key}-rgb.mp4"
        render.high.output(staged[f"{key}-rgb"], value, 0)
        for arm in ("no-compensation", "scalar", "rank-three"):
            if arm == "rank-three":
                source = ARCHIVE / "model" / key / "hero.mp4"
                expected = values["rank_three_raw_sha256"]
            else:
                folder = work / key / arm
                source = folder / "hero.mp4"
                expected = read(folder / "bounded-receipt.json")["output_sha256"]
            require_hash(source, expected, render)
            value = render.reconstruct(source, neutral, master, alpha, flows, guard, light)
            name = f"{key}-{arm}"
            staged[name] = output / f"{name}.mp4"
            render.high.output(staged[name], value, 0)
        raw = render.high.read(ARCHIVE / "model" / key / "hero.mp4").astype(np.float32)
        no_flow = clip_u8(plate + alpha[..., None] * (raw - neutral - (plate - master)))
        name = f"{key}-rank-three-no-flow"
        staged[name] = output / f"{name}.mp4"
        render.high.output(staged[name], no_flow, 0)
    light_path = work / "light-only/hero.mp4"
    light_stats = None
    if light_path.exists():
        proof = read(work / "light-only/bounded-receipt.json")
        require_hash(light_path, proof["output_sha256"], render)
        plate = np.stack([render.grade(frame, "bright", g) for frame, g in zip(master, guard, strict=True)])
        after = render.reconstruct(light_path, neutral, master, alpha, flows, guard, "bright")
        diff = np.abs(after.astype(np.float32) - clip_u8(plate))
        light_stats = {
            "diagnostic": "zero paint write; bounded original H3 decode of bright-only base",
            "decode": proof, "outside_alpha_nonzero_pixel_frames":int(np.count_nonzero(np.any(diff>0, axis=-1) & (alpha==0))),
            "interior_alpha_ge_0_9_rgb_mae":round(float(diff[alpha>=.9].mean()),6),
            "interior_alpha_ge_0_9_pixel_mae_p95":round(float(np.percentile(diff[alpha>=.9].mean(axis=-1),95)),6),
        }
    return staged, light_stats


def measure(delivery, quality, render, work, master, alpha, guard, staged, light_stats):
    meta = read(work / "prepared.json")
    hypit = work / "hypit"
    hypit.mkdir(exist_ok=True)
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    existing_profiles = set(hypit.glob("*/hypit/runtime.json"))
    try:
        source = delivery.group_build(hypit, "mother", {"master":render.MASTER},
                                      {"master":render.digest(render.MASTER)}, ffmpeg, ffprobe, 1, CRF, None, None)
        sound = (hypit / source["run"] / "continuous-audio.m4a", source["audio"])
        hashes = {key:render.digest(path) for key,path in staged.items()}
        built = delivery.group_build(hypit, "matched-arms", staged, hashes, ffmpeg, ffprobe, 1, CRF,
                                     sound, source["master_frame_hashes"])
    finally:
        for profile in sorted(set(hypit.glob("*/hypit/runtime.json")) - existing_profiles):
            try:
                delivery.native.cli(profile.parent, "runtime-down", "runtime", "down",
                                    "--runtime", profile.name, timeout=12)
            except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
                warnings.warn(f"Could not stop the experiment's local Hypit worker at {profile}: {error}")
    protocol = quality.retake.read(quality.retake.PROTOCOL)
    tracks = {key: np.rint(coords * quality.WIDTH / protocol["width"]).astype(int)
              for key, coords in quality.retake.frame_boxes(protocol).items()}
    probes = quality.motion_probes(master, tracks)
    summary = {}
    for row in built["outputs"]:
        key, arm = row["id"][:11], row["id"][12:]
        order = meta["orders"][key]["order"]
        plate = np.stack([render.grade(frame, order["light_id"], g) for frame,g in zip(master,guard,strict=True)])
        plate_u8 = clip_u8(plate)
        direction = quality.color_direction(order["paint_id"])[0]
        picture_file = hypit / built["run"] / row["file"]
        clip = quality.retake.all_frames(picture_file)
        if not all(quality.stream_checks(clip).values()):
            raise ValueError(f"Media clock or original PCM changed: {key} {arm}")
        rgb = clip.pictures
        residual = rgb.astype(np.float32) - plate_u8
        signal = quality.motion_second_difference(rgb, probes, rgb=True)
        baseline_signal = quality.motion_second_difference(plate_u8, probes, rgb=True)
        motion = quality.motion_reflection_report(signal, baseline_signal, direction=direction)
        del signal, baseline_signal, clip
        interior = alpha >= .9
        boundary = (alpha > .1) & (alpha < .9)
        protected = (alpha == 0) & (guard >= .75)
        entry = {"file_sha256": row["file_sha256"],
                 "decoded_rgb_frames_sha256": row["decoded_rgb_frames_sha256"],
                 "pre_delivery_sha256": hashes[row["id"]],
                 "interior_target_color_shift_median": round(float(np.median(residual[interior] @ direction)),6),
                 "boundary_rgb_mae":round(float(np.abs(residual[boundary]).mean()),6),
                 "protected_rgb_mae":round(float(np.abs(residual[protected]).mean()),6),
                 "motion_color":{}}
        measure_key = "p95_directional_rgb_second_difference"
        for panel, items in motion.items():
            entry["motion_color"][panel] = {
                "triplets":items["measured_triplets"],
                "across_frames_p95":items[f"{measure_key}_p95_across_frames"],
                "peak":items[f"{measure_key}_maximum_frame"][measure_key],
                "peak_frame":items[f"{measure_key}_maximum_frame"]["frame"],
            }
        if arm in ("scalar","no-compensation"):
            entry["fresh_decode"] = read(work / key / arm / "bounded-receipt.json")
        summary.setdefault(key,{})[arm] = entry
    report = meta | {
        "scope":"two selected archived orders, same original guarded 576x384 VAE workflow, before final targeted repair",
        "rgb_control":"archived same registered RGB material reference already masked once, shared optical stabilization and exposure gain",
        "flow_toggle":"rank-three-no-flow reuses the same native rank-three decode and switches off only three rounds of RGB residual stabilization",
        "scalar_matching":"one scalar beta per order matches the Frobenius norm of the projected rank-three response, before decoding",
        "protection_measure":"protected mask (paint alpha = 0 and optics guard >= 0.75); RGB MAE relative to same-grade unedited base",
        "boundary_measure":"soft paint region 0.1 < alpha < 0.9; RGB MAE relative to same-grade unedited base includes intended color",
        "interior_measure":"alpha >= 0.9; median shift along ordered palette direction relative to same-grade unedited base",
        "temporal_measure":"existing motion-aligned per-panel directional RGB statistic, lower is smaller residual; not an independent perceptual rating",
        "new_video_main_sampling":0, "hypit_version":source["hypit_version"],
        "common_delivery_crf":CRF, "common_intermediate":"libx264 qp 0, yuv420p",
        "matched_hypit_build":built["build"], "audio_pcm_48000_stereo_sample_exact_all":True,
        "zero_paint_light_only":light_stats, "measured_orders":summary,
    }
    render.dump(work / "summary.json",report)
    print(json.dumps({key:{arm:row["motion_color"]["door"] for arm,row in data.items()}
                      for key,data in summary.items()},ensure_ascii=False),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare", "decode", "light", "measure"))
    parser.add_argument("--work",type=Path,default=DEFAULT_WORK)
    parser.add_argument("--worker",type=int,choices=(2,3,4),default=2)
    args = parser.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    render, delivery, quality = initialize()
    if args.phase == "prepare":
        prepare(render,args.work)
    elif args.phase in ("decode","light"):
        decode(render,args.work,args.worker,args.phase == "light")
    else:
        master, alpha, _, _, _, guard = render.setup_source()
        staged, diagnostic = composite(render,args.work,master,alpha,guard)
        measure(delivery,quality,render,args.work,master,alpha,guard,staged,diagnostic)


if __name__ == "__main__":
    main()

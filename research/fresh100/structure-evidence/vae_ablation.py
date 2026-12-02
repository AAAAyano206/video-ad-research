"""Measure real H3 VAE responses to individual synthetic structure guards."""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(REPO / "h3-live-studio")]
from structural import apply_controls, fingerprint


def load_structure_fixture():
    source = REPO / "research/structure-controls/run.py"
    spec = importlib.util.spec_from_file_location("structure_fixture", source)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    return fixture


def ffmpeg(args):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-y", *args], timeout=120)


def padded(image):
    return ImageOps.expand(image, border=(0, 16, 0, 16))


def direction_guard(camera, center, bearing):
    points, _ = camera.project(np.stack((center, bearing)))
    (x, y), (tip_x, tip_y) = points + (0, 16)
    image = Image.new("L", (384, 256))
    draw = ImageDraw.Draw(image)
    draw.ellipse((x-16, y-21, x+16, y+21), fill=255)
    draw.line((x, y, tip_x, tip_y), fill=255, width=19)
    draw.ellipse((tip_x-9, tip_y-9, tip_x+9, tip_y+9), fill=255)
    return np.asarray(image)


def synthetic_frame(fixture, index, cabin):
    camera = fixture.Camera(index)
    _, _, _, _, human, face = fixture.actor(index)
    rgb, _ = fixture.raster(camera, [*cabin, *human, *face], fixture.background())
    base = padded(Image.fromarray(rgb))
    _, _, _, _, altered_human, altered_face = fixture.actor(index, pose_delta=.43, flip_yaw=True)
    tinted = [(v, triangle, np.array((166, 70, 54)) if tuple(color) == (43, 111, 127) else color)
              for v, triangle, color in altered_human]
    colored_backdrop = fixture.background().astype(np.float32)
    colored_backdrop *= (1.12, .98, .87)
    edited, _ = fixture.raster(camera, [*cabin, *tinted, *altered_face],
                               np.rint(colored_backdrop).clip(0,255).astype(np.uint8))
    return base, padded(Image.fromarray(edited))


def projected_masks(fixture, index, cabin):
    camera = fixture.Camera(index)
    points, center, bearing, *_ = fixture.actor(index)
    projections, z = camera.project(points)
    _, cabin_depth = fixture.raster(camera, cabin, white=True)
    visible = fixture.visible(projections, z, cabin_depth)
    pose = Image.new("L", (384, 256))
    draw = ImageDraw.Draw(pose)
    joints = projections + (0, 16)
    for a, b in fixture.BODY_EDGES:
        if visible[a] and visible[b]:
            draw.line((tuple(joints[a]), tuple(joints[b])), fill=255, width=17)
    for i in (5,6,7,8,9,10,11,12):
        if visible[i]:
            x, y = joints[i]
            draw.ellipse((x-9,y-9,x+9,y+9), fill=255)
    head_only = direction_guard(camera, center, bearing)
    bone_only = np.asarray(pose).copy()
    bone_only[head_only > 0] = 0
    return bone_only, head_only


def pack_video(images, output):
    fps = "24"
    data = b"".join(image.tobytes() for image in images)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
                    "-video_size", "384x256", "-framerate", fps, "-i", "-", "-an",
                    "-vf", "tpad=stop_mode=clone:stop=14", "-frames:v", "158",
                    "-c:v", "libx264", "-crf", "11", "-pix_fmt", "yuv420p", str(output)],
                   input=data, check=True, timeout=90)


def prepare(root, masks_only):
    fixture = load_structure_fixture()
    cabin = fixture.vehicle(True)
    if not masks_only:
        frames = [synthetic_frame(fixture, index, cabin) for index in range(fixture.FRAME_COUNT)]
        for key, index in (("source", 0), ("candidate", 1)):
            images = [frame[index] for frame in frames for _ in range(3)]
            (root / key).mkdir(exist_ok=True, parents=True)
            pack_video(images, root / key / "input.mp4")
    masks = [projected_masks(fixture, index, cabin) for index in range(fixture.FRAME_COUNT)]
    bone, face = [np.repeat(np.stack(items), 3, axis=0) for items in zip(*masks)]
    face_reversed = []
    for i in range(fixture.FRAME_COUNT):
        _, center, bearing, _, _, _ = fixture.actor(i, flip_yaw=True)
        face_reversed.append(direction_guard(fixture.Camera(i), center, bearing))
    reversed_batch = np.repeat(np.stack(face_reversed), 3, axis=0)
    np.savez_compressed(root / "masks.npz", bone=bone, face=face, reversed_face=reversed_batch)
    print(f"Registered synthetic source and candidate at {root}", flush=True)


def decode_rgb(path):
    content = ffmpeg(["-i", str(path), "-map", "0:v", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    return np.frombuffer(content, np.uint8).reshape(144,256,384,3)


def assess(base, disabled, enabled, bone, face, output):
    images = [decode_rgb(p) for p in (base, disabled, enabled)]
    source, off, on = [v.astype(np.float32) for v in images]
    pre = np.abs(off-source).mean(axis=3)
    post = np.abs(on-source).mean(axis=3)
    exterior = ~(bone | face)
    disjoint = {"visible_body_bone_band": bone, "visible_face_core": face, "unprotected_pixels": exterior}
    measurement = {key: {"rgb_samples": int(mask.sum()),
                         "unguided_mae": round(float(pre[mask].mean()), 4),
                         "guided_mae": round(float(post[mask].mean()), 4)}
                   for key, mask in disjoint.items()}
    panels = [
        ("合成夹具 / H3 VAE 基线", images[0]),
        ("同一候选 / 骨架面向未约束", images[1]),
        ("同一候选 / 骨架面向约束", images[2]),
    ]
    positions = (18, 65, 124)
    w, h, m, gap = 372, 248, 19, 10
    image = Image.new("RGB", (m*2+w*3+gap*2, 112+len(positions)*(h+gap)), "#eef4f1")
    draw = ImageDraw.Draw(image)
    def font(size):
        root = Path("/System/Library/Fonts/STHeiti Medium.ttc")
        return ImageFont.truetype(str(root), size, 1) if root.is_file() else ImageFont.load_default(size=size)
    draw.text((m, 11), "同一潜变量候选｜骨架和面向约束实际进入原 H3 VAE", font=font(31), fill="#153940")
    draw.text((m, 51), "自建座舱。候选同时改变服色、朝向和手臂姿态，约束只保护已有的前景结构。", font=font(19), fill="#446469")
    for k, (label, stream) in enumerate(panels):
        x = m+k*(w+gap)
        draw.text((x, 80), label, font=font(19), fill="#176e68")
        for i, frame in enumerate(positions):
            y = 108+i*(h+gap)
            tile = Image.fromarray(stream[frame]).resize((w,h), Image.Resampling.LANCZOS)
            image.paste(tile, (x,y))
            if k == 0:
                draw.rounded_rectangle((x+5,y+4,x+56,y+26), 4, fill="#104751")
                draw.text((x+9,y+6), f"F{frame:03d}", font=font(14), fill="white")
    image.save(output / "synthetic-stock-vae-ablation.jpg", quality=90, subsampling=0)
    return measurement


def latent_run(root, output, worker):
    from engine.latent_ad_batch import read_latent, save_latent, vae_job
    paths, encode = {}, {}
    for kind in ("source", "candidate"):
        paths[kind], encode[kind] = vae_job("encode", root / kind / "input.mp4", root / kind, worker)
    base, candidate = [read_latent(paths[kind]) for kind in ("source", "candidate")]
    bank = np.load(root / "masks.npz")
    bone, face = bank["bone"], bank["face"]
    full = np.full_like(bone, 255)
    blank = np.zeros_like(bone)
    guard = np.maximum(bone, face)
    def run_gate(data):
        return apply_controls(base, candidate, {"background": full, "person": data,
                                               "vehicle_guard": blank}, kind="background")
    guided, combined_metrics = run_gate(guard)
    bone_tensor, bone_metrics = run_gate(bone)
    face_tensor, face_metrics = run_gate(face)
    reversed_tensor, _ = run_gate(bank["reversed_face"])
    metrics = {"bone_only": bone_metrics, "face_only": face_metrics, "combined": combined_metrics}
    stats = {"bone_and_face_differ_tensor_values": int(np.count_nonzero(bone_tensor != face_tensor)),
             "adds_face_tensor_values": int(np.count_nonzero(bone_tensor != guided)),
             "adds_bone_tensor_values": int(np.count_nonzero(face_tensor != guided)),
             "reversing_face_bearing_tensor_values": int(np.count_nonzero(face_tensor != reversed_tensor)),
             "preserve_candidate_value_count": int(np.count_nonzero(guided == candidate)),
             "preserve_base_value_count": int(np.count_nonzero(guided == base))}
    assert min(stats[key] for key in ("adds_face_tensor_values", "adds_bone_tensor_values",
                                     "reversing_face_bearing_tensor_values")) > 0
    out_tensor = root / "guided.latent"
    save_latent(out_tensor, guided)
    paths["guided"] = out_tensor
    decoded, decode = {}, {}
    for name, data in paths.items():
        decoded[name], decode[name] = vae_job("decode", data, root / "decoded" / name, worker)
    output.mkdir(exist_ok=True, parents=True)
    measure = assess(decoded["source"], decoded["candidate"], decoded["guided"], bone > 0, face > 0, output)
    receipt = {
        "evidence_scope": "Local synthetic rig, stock original H3 video VAE via ModelArts research worker",
        "frames_measured": 144,
        "learned_controlnet": False,
        "h3_denoise_or_text_model_calls": 0,
        "h3_vae_encodes": 2,
        "h3_vae_decodes": 3,
        "source_clip_sha256": fingerprint(root / "source/input.mp4"),
        "shared_candidate_clip_sha256": fingerprint(root / "candidate/input.mp4"),
        "input_structure_masks_sha256": fingerprint(root / "masks.npz"),
        "tensor_control_stats": metrics,
        "tensor_ablations": stats,
        "rgb_ablation_against_vae_baseline": measure,
        "encode": {k: {a: v[a] for a in ("prompt_id", "model", "input_sha256", "output_sha256", "seconds")} for k,v in encode.items()},
        "decode": {k: {a: v[a] for a in ("prompt_id", "model", "input_sha256", "output_sha256", "seconds")} for k,v in decode.items()},
    }
    (output / "synthetic-stock-vae-ablation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--prepare-masks", action="store_true")
    action.add_argument("--worker", type=int)
    args = parser.parse_args()
    if args.prepare or args.prepare_masks:
        prepare(args.runtime, masks_only=args.prepare_masks)
    else:
        latent_run(args.runtime, HERE, args.worker)

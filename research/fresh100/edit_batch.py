"""Build new H3 VAE variants from exactly one frozen fresh master."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "h3-live-studio"))
from engine.latent_ad_batch import SHAPE, read_latent, save_latent, vae_job
from engine.modelarts import ssh_argv

MASTER_SHA256 = "8998bea8e1ef2fe29d63e5e7456c92a03e83f2d85520350dd56591026b980d7e"
FRAME_COUNT, HEIGHT, WIDTH = 144, 256, 384
# Paint colors set diffuse hue and saturation. Existing highlights remain
# close to neutral. All reference clips are deterministically derived from the
# checked master; independent comparison clips are inaccessible to this script.
PAINTS = (
    ("ruby", "宝石红", (188, 52, 45), .94),
    ("cobalt", "钴蓝", (52, 108, 187), .94),
    ("jade", "翡翠绿", (51, 140, 110), .94),
    ("bronze", "砂岩铜", (173, 114, 61), .88),
    ("plum", "李子紫", (143, 92, 157), .88),
    ("slate", "石墨灰", (96, 106, 117), .91),
    ("ivory", "珍珠白", (190, 178, 156), 1.11),
    ("teal", "海松青", (54, 135, 150), 1.01),
    ("orange", "熔岩橙", (212, 118, 52), 1.03),
    ("rose", "烟粉", (182, 130, 147), 1.11),
)
# Color treatments of one physical coastal setting; no location or clock claim.
LIGHTS = (
    ("neutral", "自然日光", (1.0, 1.0, 1.0), 1.0, 1.0),
    ("warm", "暖阳", (1.095, 1.01, .905), 1.03, 1.03),
    ("cool", "冷晴光", (.895, .98, 1.12), .99, 1.04),
    ("late", "薄暮色", (.975, .936, 1.06), .84, 1.08),
    ("bright", "明亮薄云", (1.01, 1.025, 1.04), 1.16, .74),
    ("soft", "柔和漫射", (1.025, 1.00, .97), 1.04, .69),
    ("amber", "琥珀逆光", (1.12, 1.025, .86), .90, 1.08),
    ("marine", "海雾冷光", (.91, 1.025, 1.045), 1.03, .68),
    ("violet", "蓝紫余光", (1.055, .93, 1.115), .92, .83),
    ("clear", "澄透日光", (.99, 1.015, 1.00), 1.09, 1.19),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def read_rgb(path):
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={WIDTH}:{HEIGHT}",
           "-an", "-pix_fmt", "rgb24", "-f", "rawvideo", "-threads", "1", "pipe:1"]
    data = subprocess.check_output(cmd, timeout=45)
    frames = np.frombuffer(data, dtype=np.uint8).reshape(-1, HEIGHT, WIDTH, 3)
    if len(frames) != FRAME_COUNT:
        raise ValueError(f"Expected 144 frames, got {len(frames)} at {path}")
    return frames


def write_reference(path, frames):
    if path.is_file():
        return
    tmp = path.with_suffix(".part.mp4")
    values = np.clip(frames, 0, 255).astype(np.uint8, copy=False)
    padded = np.concatenate([values, np.repeat(values[-1:], 14, axis=0)])
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", "24", "-i", "-",
        "-an", "-c:v", "libx264", "-threads", "2", "-preset", "ultrafast",
        "-crf", "10", "-pix_fmt", "yuv420p", str(tmp),
    ], input=padded.tobytes(), check=True, timeout=45)
    tmp.replace(path)


def tone_paint(rgb, color, exposure, mask):
    rgb = rgb.astype(np.float32)
    t = np.asarray(color, dtype=np.float32)
    luma_coeff = np.array([.2126, .7152, .0722], dtype=np.float32)
    t = t - (t @ luma_coeff)
    y = (rgb @ luma_coeff)[..., None]
    # Preserve window reflections via the guide mask; within paint preserve
    # luminance texture and taper chroma near clipping and in deep shadows.
    curve = np.clip((y - 19) / 60, 0, 1) * np.clip((255 - y) / 88, .23, 1)
    neutral = np.clip((y - 12)*exposure + 12, 0, 255)
    colored = neutral + .98 * curve * t + .28 * (rgb - y)
    return rgb + mask[..., None] * (np.clip(colored, 0, 255) - rgb)


def tone_light(rgb, gains, exposure, contrast, car, guard):
    rgb = rgb.astype(np.float32)
    gf = np.asarray(gains, dtype=np.float32)
    y = (rgb @ np.array([.2126, .7152, .0722], dtype=np.float32))[..., None]
    cold = 126 + (rgb - 126) * contrast
    changed = np.clip(cold * gf * exposure, 0, 255)
    # Apply full grade away from the car. Keep the vehicle lit consistently
    # with the scene but avoid the diffuse paint becoming the grading mask.
    amount = (1 - .38*car - .23*guard)[..., None]
    if contrast < .75:
        changed = changed*.96 + (y*.25 + 22)*.04
    return rgb + amount * (changed-rgb)


def load_masks(path):
    with np.load(path, allow_pickle=False) as archive:
        maps = {key: archive[key].astype(np.float32) for key in ("paint", "car", "guard", "background")}
    for key, values in maps.items():
        if values.shape != (FRAME_COUNT, HEIGHT, WIDTH) or not np.isfinite(values).all():
            raise ValueError(f"Bad structural mask {key}: {values.shape}")
        if values.max() > 1:
            values /= 255
        if values.min() < 0 or values.max() > 1:
            raise ValueError(f"Mask {key} outside range")
    return maps


def latent_mask(values):
    # The H3 encoder uses a padded 158-frame input with a 47-cell temporal
    # output. Sample the corresponding projected guide at each temporal cell.
    result = []
    for f in np.clip(np.rint(np.linspace(0, 157, SHAPE[2])).astype(int), 0, FRAME_COUNT-1):
        rendered = Image.fromarray(np.rint(values[f]*255).astype(np.uint8))
        low = rendered.resize((SHAPE[-1], SHAPE[-2]), Image.Resampling.BOX)
        result.append(np.asarray(low, dtype=np.float32)/255)
    return np.asarray(result, dtype=np.float32)[None, None]


def projection(work):
    path = work / "private-projection.json"
    if path.is_file():
        payload = json.loads(path.read_text())
    else:
        source = (REPO / "research/weight-probe/projection_remote.py").read_text().split('if __name__ == "__main__":')[0]
        reader = source + '''
model = Path.home() / "work" / "obs-kd-huabei3/ComfyUI/models/vae" / MODEL
keys = ("post_quant_conv.weight", "post_quant_conv.bias", "latents_mean", "latents_std")
with model.open("rb") as stream:
    base, keyspec = header(stream)
    rows = [tensor(stream, base, keyspec[key]) for key in keys]
sha = hashlib.sha256(b"".join(raw for _, raw in rows)).hexdigest()
with model.open("rb") as stream:
    base, keyspec = header(stream)
    again = [tensor(stream, base, keyspec[key]) for key in keys]
assert sha == hashlib.sha256(b"".join(raw for _, raw in again)).hexdigest()
print(json.dumps({"slice_sha256": sha, "model_unchanged": True,
                  "tensors": [values.tolist() for values, _ in rows]}))
'''
        response = subprocess.run([*ssh_argv(), shlex.join(["python3", "-c", reader])],
                                  text=True, capture_output=True, timeout=35, check=True)
        payload = json.loads(response.stdout)
        assert payload["model_unchanged"]
        dump(path, payload)
    w, bias, mean, std = (np.asarray(v, dtype=np.float64) for v in payload["tensors"])
    return w.reshape(24, 24), bias.reshape(24), mean.reshape(24), std.reshape(24), payload["slice_sha256"]


def weight_guard(edited, base, guard, layer):
    w, bias, mean, std, weight_sha = layer
    flatten = lambda x: x[0].transpose(1, 2, 3, 0).reshape(-1, 24).astype(np.float64)
    z = flatten(edited) * std + mean
    target = flatten(base) * std + mean
    gate = np.clip(guard.reshape(-1, 1), 0, .95)
    train = (gate[:, 0] > .08) & ((np.arange(len(z)) // (16*24)) % 3 != 1)
    test = (gate[:, 0] > .08) & ~train
    design = z[train] * gate[train]
    residual = (target[train]-z[train]) @ w.T
    gram = design.T @ design
    fit = np.linalg.solve(gram + (.06*np.trace(gram)/24 + 1e-9)*np.eye(24), design.T @ residual).T
    u, singular, vh = np.linalg.svd(fit, full_matrices=False)
    patch = singular[0] * np.outer(u[:, 0], vh[0])
    patch *= min(.58, .014*np.linalg.norm(w)/max(1e-12, np.linalg.norm(patch)))
    original_activation = z @ w.T + bias
    desired = target @ w.T + bias
    old_error = np.mean((original_activation[test] - desired[test])**2)
    change = gate * (z @ patch.T)
    new_error = np.mean((original_activation[test] + change[test] - desired[test])**2)
    if new_error > old_error:
        denom = np.sum(change[test]**2)
        amplitude = float(np.clip(-np.sum((original_activation[test]-desired[test])*change[test])/max(denom, 1e-20), 0, 1))
        patch *= amplitude * .55
    copy = w.copy()
    copy += patch
    visited = z @ copy.T + bias
    expected = original_activation + gate*(visited-original_activation)
    equivalent = (np.linalg.solve(w, (expected-bias).T).T - mean)/std
    shaped = equivalent.reshape(47, 16, 24, 24).transpose(3, 0, 1, 2)[None].astype(np.float32)
    checked = (flatten(shaped)*std + mean) @ w.T + bias
    error = float(np.max(np.abs(checked-expected)))
    if error > 1e-5:
        raise ArithmeticError("In-memory projection and equivalent VAE input disagree")
    final_error = float(np.mean((expected[test]-desired[test])**2))
    return shaped, {"matrix_slice_sha256": weight_sha, "projection": "post_quant_conv",
                    "rank": int(np.linalg.matrix_rank(patch)), "relative_change": float(np.linalg.norm(patch)/np.linalg.norm(w)),
                    "test_cells": int(np.count_nonzero(test)), "guard_activation_rmse_before": float(np.sqrt(old_error)),
                    "guard_activation_rmse_after": float(np.sqrt(final_error)), "equivalence_abs_max": error}


def order_rows():
    return [
        {"id": f"variant-{i*10+j+1:03d}", "paint_id": p[0], "paint_zh": p[1],
         "light_id": l[0], "light_zh": l[1], "vehicle": "same_silver_coupe_geometry",
         "location": "same_coastal_turnout", "identity": "same_original_driver"}
        for i, p in enumerate(PAINTS) for j, l in enumerate(LIGHTS)
    ]


def prepare_basis(work, master, masks, workers):
    base = work / "basis" / "base"
    base_ref = base / "reference.mp4"
    base.mkdir(parents=True, exist_ok=True)
    rgb = read_rgb(master)
    write_reference(base_ref, rgb)
    lane_ids = list(workers)
    tasks = [[("base", None)]] + [[] for _ in lane_ids[1:]]
    paint_tasks = [(p[0], ("paint", p)) for p in PAINTS]
    light_tasks = [(l[0], ("light", l)) for l in LIGHTS if l[0] != "neutral"]
    for i, task in enumerate(paint_tasks + light_tasks):
        tasks[i % len(tasks)].append(task)

    def lane(worker, queue):
        result = {}
        for name, entry in queue:
            folder = work / "basis" / name
            folder.mkdir(parents=True, exist_ok=True)
            ref = folder / "reference.mp4"
            if entry and not ref.is_file():
                kind, definition = entry
                if kind == "paint":
                    desired = tone_paint(rgb, definition[2], definition[3], masks["paint"])
                else:
                    desired = tone_light(rgb, *definition[2:], masks["car"], masks["guard"])
                write_reference(ref, desired)
            code, receipt = vae_job("encode", ref, folder, worker)
            result[name] = {"code": code, "receipt": receipt, "reference_sha256": digest(ref)}
            print(f"basis {name}: worker {worker}, {receipt['seconds']:.3f}s", flush=True)
        return result

    with ThreadPoolExecutor(max_workers=len(tasks)) as queue:
        futures = [queue.submit(lane, i, batch) for i, batch in zip(lane_ids, tasks, strict=True)]
        records = {}
        for future in as_completed(futures):
            records.update(future.result())
    dump(work / "basis.json", {key: {k: v for k, v in entry.items() if k != "code"} for key, entry in records.items()})
    return {name: read_latent(value["code"]) for name, value in records.items()}


def read_basis(work):
    return {key: read_latent(work / "basis" / key / "code.latent")
            for key in ("base", *(v[0] for v in PAINTS), *(l[0] for l in LIGHTS if l[0] != "neutral"))}


def make_edit(data, row, masks, off=False):
    base = data["base"]
    dp = data[row["paint_id"]] - base
    dl = data.get(row["light_id"], base) - base
    if off:
        return base + dp + dl
    # The structural guides influence the actual edited tensor. A feathered
    # paint support and an independent guard reduce known decoder bleeding.
    # The guard attenuates, rather than eliminating, the ambient shift so
    # paint and glass still share the scene's light.
    paint = masks["paint"]
    guard = masks["guard"]
    paint_weight = (.62 + .38*np.clip(paint*2.8, 0, 1)) * (1 - .46*guard)
    light_weight = 1 - .18*guard
    composed = base + paint_weight*dp + light_weight*dl
    return composed


def render(work, data, masks, workers, jobs, ablate):
    lm = {k: latent_mask(m) for k, m in masks.items()}
    layer = projection(work)
    active = [(r, "full") for r in jobs]
    if ablate:
        active += [(r, name) for r in jobs for name in ("uncontrolled", "no_weight")]
    queues = [active[i::len(workers)] for i in range(len(workers))]
    root = work / "decoded"
    root.mkdir(parents=True, exist_ok=True)

    def lane(worker, todo):
        for row, branch in todo:
            vid = row["id"]
            folder = work / "variant-work" / vid / branch
            folder.mkdir(parents=True, exist_ok=True)
            latent = folder / "variant.latent"
            variants = make_edit(data, row, lm, off=branch == "uncontrolled")
            effect = None
            if branch == "full":
                variants, effect = weight_guard(variants, data["base"], lm["guard"], layer)
            save_latent(latent, variants)
            clip, received = vae_job("decode", latent, folder, worker)
            name = vid if branch == "full" else f"{vid}-{branch}"
            output = root / f"{name}.mp4"
            if not output.is_file():
                output.hardlink_to(clip)
            if digest(output) != received["output_sha256"]:
                raise RuntimeError("Published input disagrees with the VAE receipt")
            record = {"task": row, "branch": branch, "variant_latent_sha256": digest(latent),
                      "vae_decode": received, "weight_intervention": effect}
            dump(folder / "lineage.json", record)
            print(f"{name}: VAE {received['seconds']:.3f}s", flush=True)

    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        futures = [pool.submit(lane, worker, todo) for worker, todo in zip(workers, queues, strict=True)]
        for attempt in as_completed(futures):
            attempt.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "pilot", "full"))
    parser.add_argument("--work", type=Path, default=REPO / ".runtime/fresh100")
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--workers", type=int, nargs="+", choices=(2,3,4), default=[2,3])
    args = parser.parse_args()
    work = args.work.resolve()
    master = work / "sources" / "master.mp4"
    if digest(master) != MASTER_SHA256:
        raise ValueError("The new campaign master does not match the pre-registered hash")
    if len(set(args.workers)) != len(args.workers):
        raise ValueError("Use each ModelArts research worker only once")
    masks = load_masks(args.masks)
    if args.mode == "prepare":
        prepare_basis(work, master, masks, args.workers)
    else:
        jobs = order_rows()
        dump(work / "orders.json", {"master_sha256": MASTER_SHA256, "comparison_as_donor": False,
                                   "previous_batch_as_donor": False, "structural_mask_sha256": digest(args.masks),
                                   "order_text_tokens": 0, "orders": jobs})
        pilot_ids = {"variant-001", "variant-015", "variant-028", "variant-097"}
        selected = [r for r in jobs if args.mode == "full" or r["id"] in pilot_ids]
        render(work, read_basis(work), masks, args.workers, selected, args.mode == "pilot")


if __name__ == "__main__":
    main()

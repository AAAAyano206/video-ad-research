"""Controlled one-shot rain module ablation with actual Hypit delivery."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / ".runtime/peer-review-revision/ablation"
ARCHIVE = ROOT / ".runtime/production-proof/weather/v01"
W, H, N = 384, 256, 144
CHECKPOINT = "924832324df60052c8bca092f0e78d76fe82e9c6583d7fd1131c53e11876ff06"
ROLES = ("guide-only", "vae-rank0", "vae-rank3")
REGIONS = ("road_core", "road_transition", "vehicle_core", "tire_contacts", "top")
CONTRASTS = (("guide-only", "master"), ("vae-rank0", "guide-only"),
             ("vae-rank3", "guide-only"), ("vae-rank3", "vae-rank0"))
LUMA = np.array([.2126, .7152, .0722], np.float32)


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def command(*argv, timeout=150):
    return subprocess.run([str(arg) for arg in argv], capture_output=True, check=True, timeout=timeout).stdout


def rain_module():
    os.chdir(ROOT)
    spec = importlib.util.spec_from_file_location("registered_active_rain", ROOT / "research/production-proof/weather/active_rain.py")
    rain = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rain)
    return rain


def verify_archived(rain):
    staged = load(ARCHIVE / "staged.json")
    if staged["crop_shape"] != [rain.CPU_W, rain.CPU_H, rain.PAD]:
        raise ValueError("Archived H3 crop geometry is not the registered shape")
    for name, expected in staged["inputs"].items():
        if digest(ARCHIVE / name) != expected:
            raise ValueError(f"Archived crop fingerprint changed: {name}")
    base, base_note = rain.verified_job(ARCHIVE, "vae-base", ARCHIVE / "base-crop.mp4", "encode")
    guide, guide_note = rain.verified_job(ARCHIVE, "vae-guide", ARCHIVE / "guide-crop.mp4", "encode")
    neutral, neutral_note = rain.verified_job(ARCHIVE, "neutral", base, "decode")
    rank3, rank3_note = rain.verified_job(ARCHIVE, "edited", ARCHIVE / "guarded.latent", "decode")
    for note in (base_note, guide_note, neutral_note, rank3_note):
        if note["checkpoint_header_sha256"] != CHECKPOINT or note["matrix_mode"] != "dequant":
            raise ValueError("Original H3 VAE checkpoint or dequantization mode changed")
    if digest(ARCHIVE / "guarded.latent") != load(ARCHIVE / "weight.json")["edited_latent_sha256"]:
        raise ValueError("Rank-three edited tensor did not match its archive")
    return base, guide, neutral, rank3, (base_note, guide_note, neutral_note, rank3_note)


def modelarts_probe():
    sys.path.insert(0, str(ROOT / "h3-live-studio"))
    from engine.modelarts import ssh_argv

    probe = """
import fcntl, hashlib, json, os, struct
from pathlib import Path

root = Path.home() / 'work/minimax-h3-deployment'
name = 'minimax_h3_video_vae_int8_convrot.safetensors'
locations = [root/'ComfyUI/models/vae',Path.home()/'work/obs-kd-huabei3/ComfyUI/models/vae',root/'models/vae',root/'shared_models/vae']
model = next(p/name for p in locations if (p/name).is_file())
with model.open('rb') as f:
    size = struct.unpack('<Q',f.read(8))[0]
    if not 0 < size < 32*1024**2: raise ValueError('Unexpected checkpoint header size')
    fingerprint = hashlib.sha256(f.read(size)).hexdigest()
available = next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
for limit,current in [('/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory.current'),('/sys/fs/cgroup/memory/memory.limit_in_bytes','/sys/fs/cgroup/memory/memory.usage_in_bytes')]:
    if Path(limit).exists() and Path(limit).read_text().strip() != 'max':
        available = min(available,int(Path(limit).read_text())-int(Path(current).read_text()))
        break
ids = []
for i in range(1,5):
    pid = (root/'runtime'/f'worker-{i}.pid').read_text().strip()
    stat = (Path('/proc')/pid/'stat').read_text().rsplit(')',1)[1].split()
    ids.append((pid,stat[19]))
lock = Path.home()/'work/h3-quality-round-cpu/one-process.lock'
busy = False
if lock.is_file():
    with lock.open('r') as f:
        try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: busy = True
model_stat = model.stat()
print(json.dumps(dict(memory_available_gib=round(available/1024**3,3),
    cpu_affinity=len(os.sched_getaffinity(0)),
    existing_worker_fingerprint=hashlib.sha256(repr(ids).encode()).hexdigest(),
    worker_count=len(ids), cpu_research_busy=busy, checkpoint_header_sha256=fingerprint,
    checkpoint_identity_sha256=hashlib.sha256(repr((model_stat.st_ino,model_stat.st_size,model_stat.st_mtime_ns,model_stat.st_ctime_ns)).encode()).hexdigest())))
"""
    return json.loads(command(*ssh_argv(), shlex.join(["python3", "-B", "-c", probe]), timeout=22))


def prepare_and_decode(rain):
    WORK.mkdir(parents=True, exist_ok=True)
    base_path, target_path, _, _, _ = verify_archived(rain)
    base, target = [rain.media.latent(path) for path in (base_path, target_path)]
    _, _, time_slots, rows, columns = base.shape
    roads = rain.crop(rain.padded(rain.guide_data()[5]))
    chosen = [min(rain.PAD - 1, 17 * (i // 5) + 4 * (i % 5)) for i in range(time_slots)]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    fields = [cv2.resize(cv2.dilate(roads[i], kernel), (columns, rows), interpolation=cv2.INTER_AREA)
              for i in chosen]
    scope = rain.ramp(.02, .70, np.stack(fields))[None, None]
    rank0 = base + (1.31 * (target - base) * scope).astype(np.float32)
    guarded = rain.media.latent(ARCHIVE / "guarded.latent")
    outside = np.broadcast_to(scope == 0, base.shape)
    if not (np.array_equal(rank0[outside], base[outside]) and np.array_equal(guarded[outside], base[outside])):
        raise ValueError("A latent arm escaped the recorded write scope")
    rank0_file = WORK / "rank0.latent"
    rain.media.write_latent(rank0_file, rank0)
    epoch = modelarts_probe()
    if (epoch["memory_available_gib"] < 64 or epoch["cpu_affinity"] < 8 or epoch["cpu_research_busy"]
            or epoch["checkpoint_header_sha256"] != CHECKPOINT or epoch["worker_count"] != 4):
        raise RuntimeError("Read-only ModelArts preflight could not verify an available isolated CPU slot")
    save(WORK / "probe-before.json", epoch)
    prepare = {
        "protocol_sha256": digest(HERE / "PROTOCOL.md"), "latent_shape": list(base.shape),
        "latent_rank0_sha256": digest(rank0_file), "latent_rank3_sha256": digest(ARCHIVE / "guarded.latent"),
        "rank3_nonzero_component_difference": int(np.count_nonzero(rank0 != guarded)),
        "latent_outside_support_writes": 0,
    }
    save(WORK / "prepare.json", prepare)
    command(sys.executable, "-B", ROOT / "research/quality-round/cpu-vae/run.py",
            "decode", rank0_file, "--out", WORK / "rank0",
            "--width", rain.CPU_W, "--height", rain.CPU_H, "--frames", rain.N,
            "--matrix", "dequant", "--timeout", 150, timeout=185)
    after = modelarts_probe()
    save(WORK / "probe-after.json", after)
    if any(epoch[k] != after[k] for k in ("checkpoint_identity_sha256", "existing_worker_fingerprint")):
        raise ValueError("Remote process or checkpoint identity changed across the experiment")


def reproduce_rank3_input(rain):
    check = WORK / "archived-fit-check"
    check.mkdir(exist_ok=True)
    for name in ("staged.json", "base-crop.mp4", "guide-crop.mp4", "vae-base", "vae-guide"):
        path = check / name
        if not path.exists():
            path.symlink_to(ARCHIVE / name)
        if path.resolve() != (ARCHIVE / name).resolve():
            raise ValueError("Rank-three fit check is not using the exact original input")
    rain.fit_native(check)
    if digest(check / "guarded.latent") != digest(ARCHIVE / "guarded.latent"):
        raise ValueError("The recomputed rank-three input must exactly match the archived decode")
    return load(check / "weight.json")


def masks_for(rain, roads, car, guards):
    rows = np.arange(H)[None, :, None]
    interior = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return {
        "road_core": roads >= .58,
        "road_transition": (roads >= .08) & (roads < .58) & (rows >= rain.CROP_TOP),
        "vehicle_core": np.stack([cv2.erode(m.astype(np.uint8), interior).astype(bool) for m in car]),
        "tire_contacts": guards,
        "top": np.broadcast_to(rows < 96, (N, H, W)),
    }


def compose(rain, sources, neutral, outputs):
    source, car, poses, _, wet, roads, guards, _ = sources
    del sources
    local = {}
    n = rain.read(neutral, rain.CPU_W, rain.CPU_H).astype(np.float32)
    for role, clip in outputs.items():
        diff = rain.read(clip, rain.CPU_W, rain.CPU_H).astype(np.float32) - n
        local[role] = [cv2.resize(frame, (W, rain.CROP_H), interpolation=cv2.INTER_CUBIC) for frame in diff]
    blank = np.zeros((H, W, 3), np.float32)
    results = {role: [] for role in ROLES}
    for frame, (c, pose, road, guard, w) in enumerate(zip(car, poses, roads, guards, wet, strict=True)):
        rx, ry, fx, fy = pose
        near_support = np.maximum(rain.circle(rx - 16., ry - 3., 15., 6.), rain.circle(fx - 8., fy - 2., 9., 4.))
        aerial = (*rain.wet_streak_layer(frame, c), rain.surface_impacts(frame, road, c, pose))
        for role in ROLES:
            if role == "guide-only":
                base = w
            else:
                field = blank.copy()
                field[rain.CROP_TOP:rain.CROP_TOP + rain.CROP_H] = local[role][frame]
                residual = np.clip(rain.blur(field, 1.35), -12., 14.) * .87 * road[..., None]
                residual[c | guard] = 0.
                near_basis = .63 * near_support[..., None] * residual
                wet_signal = w.astype(np.float32) + residual - near_basis
                base = np.rint(np.clip(wet_signal + rain.shadow_schedule(frame / rain.FPS) * near_basis, 0., 255.)).astype(np.uint8)
            v, _ = rain.optical_frame(base, c, frame, road, guard, pose, aerial=aerial)
            results[role].append(v)
    films = {role: np.stack(items) for role, items in results.items()}
    masks = masks_for(rain, roads, car, guards)
    support = (roads > 0) & ~guards & ~car & (np.arange(H)[None, :, None] >= rain.CROP_TOP)
    reference = films["guide-only"]
    writes = {role: int(np.count_nonzero(np.any(films[role] != reference, axis=3) & ~support))
              for role in ROLES[1:]}
    if any(writes.values()):
        raise ValueError("Native difference escaped the common pixel write support")
    return films, masks, writes


def videos_in_evidence():
    return {role: HERE / "evidence" / (role + ".mp4") for role in ("master", *ROLES)}


def export(rain):
    prepared = load(WORK / "prepare.json")
    if prepared["protocol_sha256"] != digest(HERE / "PROTOCOL.md"):
        raise ValueError("Diagnostic protocol changed since the decode")
    _, _, neutral, rank3, archive_notes = verify_archived(rain)
    rank0, rank0_note = rain.verified_job(WORK, "rank0", WORK / "rank0.latent", "decode")
    if rank0_note["input_sha256"] != prepared["latent_rank0_sha256"] or rank0_note["checkpoint_header_sha256"] != CHECKPOINT:
        raise ValueError("Uncompensated decode does not match its input or checkpoint")
    if any(not note["checkpoint_disk_identity_unchanged"] or note["worker_queue_submissions"]
           for note in (*archive_notes, rank0_note)):
        raise ValueError("ModelArts safety receipt failed")
    rank3_fit = reproduce_rank3_input(rain)
    start = time.monotonic()
    films, masks, writes = compose(rain, rain.guide_data(), neutral, {"vae-rank0": rank0, "vae-rank3": rank3})
    paths, receipt = rain.deliver(WORK, films)
    del films
    evidence = HERE / "evidence"
    evidence.mkdir(exist_ok=True)
    for role, output in videos_in_evidence().items():
        shutil.copyfile(paths["source_direct_hypit"] if role == "master" else paths[role], output)
    np.savez_compressed(HERE / "evaluation-regions.npz", **masks)
    save(HERE / "run-receipt.json", {
        "protocol_sha256": digest(HERE / "PROTOCOL.md"), "script_sha256": digest(Path(__file__)),
        "staging": prepared, "source_before_and_after": [load(WORK / "probe-before.json"), load(WORK / "probe-after.json")],
        "recomputed_rank3_fit_equal_to_archived_input": rank3_fit,
        "archived_original_h3_jobs": dict(zip(("encode-base", "encode-guide", "decode-neutral", "decode-rank3"), archive_notes, strict=True)),
        "uncompensated_job": rank0_note, "new_h3_vae_cpu_decode_jobs": int(not rank0_note["cache_hit"]),
        "new_h3_video_generation_jobs": 0, "new_h3_npu_jobs": 0, "hypit_builds": receipt["hypit_builds"],
        "hypit_delivery_audio": receipt["audio"], "hypit_edits": {k: v for k, v in zip(ROLES, receipt["variants"], strict=True)},
        "hypit_master": receipt["master"], "rank0_and_3_outside_pixel_scope": writes,
        "analysis_mask_sha256": digest(HERE / "evaluation-regions.npz"),
        "local_authoring_and_delivery_wall_s": round(time.monotonic() - start, 3),
    })


def frames(path):
    output = command("ffmpeg", "-nostdin", "-v", "error", "-threads", 1, "-i", path, "-an",
                     "-frames:v", N, "-pix_fmt", "rgb24", "-threads", 1, "-f", "rawvideo", "-")
    return np.frombuffer(output, dtype=np.uint8).reshape(N, H, W, 3)


def manifest(receipt):
    rows = {}
    for role, path in videos_in_evidence().items():
        info = json.loads(command("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
                                  "-show_frames", "-show_entries",
                                  "stream=width,height,avg_frame_rate,pix_fmt:frame=best_effort_timestamp_time",
                                  "-of", "json", path))
        shape = info["streams"][0]
        assert (shape["width"], shape["height"], shape["avg_frame_rate"]) == (W, H, "24/1")
        clocks = [float(row["best_effort_timestamp_time"]) for row in info["frames"]]
        assert len(clocks) == N and max(abs(v - i / 24) for i, v in enumerate(clocks)) < 1e-6
        pcm = command("ffmpeg", "-nostdin", "-v", "error", "-i", path, "-map", "0:a:0",
                      "-f", "s16le", "-ac", "2", "-ar", "48000", "-")
        assert len(pcm) == 288000 * 2 * 2
        fingerprint = digest(path)
        original = receipt["hypit_master"] if role == "master" else receipt["hypit_edits"][role]
        if fingerprint != original["file_sha256"]:
            raise ValueError("Published Hypit video differs from its original receipt")
        rows[role] = {
            "file": str(path.relative_to(HERE)), "file_sha256": fingerprint,
            "decoded_pcm_sha256": hashlib.sha256(pcm).hexdigest(),
            "pcm_samples_per_channel_48khz": len(pcm) // 4,
            "first_timestamp_s": clocks[0], "last_timestamp_s": clocks[-1],
            "decoded_frames": N, "fps": shape["avg_frame_rate"], "frame_size": [W, H],
        }
    if len({row["decoded_pcm_sha256"] for row in rows.values()}) != 1:
        raise ValueError("Hypit outputs do not carry the same decoded PCM")
    return rows


def measure():
    receipt = load(HERE / "run-receipt.json")
    files = videos_in_evidence()
    report = {"manifest": manifest(receipt), "comparisons": {}}
    if digest(HERE / "evaluation-regions.npz") != receipt["analysis_mask_sha256"]:
        raise ValueError("Region mask fingerprint differs from the experimental receipt")
    with np.load(HERE / "evaluation-regions.npz", allow_pickle=False) as data:
        masks = {key: data[key] for key in REGIONS}
    for edit, base in CONTRASTS:
        a, b = frames(files[edit]), frames(files[base])
        samples = {region: [] for region in REGIONS}
        for i in range(N):
            rgb = a[i].astype(np.float32) - b[i]
            y = rgb @ LUMA
            error = np.abs(rgb).mean(axis=-1)
            for region, region_mask in masks.items():
                spatial = region_mask[i]
                pixels = int(np.count_nonzero(spatial))
                if pixels:
                    v = y[spatial]
                    samples[region].append({
                        "frame": i, "pixels": pixels, "signed_y": float(v.mean()),
                        "abs_y": float(np.abs(v).mean()), "rgb_mae": float(error[spatial].mean()),
                        "abs_y_over_2_fraction": float(np.count_nonzero(np.abs(v) > 2) / pixels),
                    })
        summary = {region: {"frames": len(series), **{
            key: {name: round(float(np.percentile([row[key] for row in series], percentile)), 6)
                  for name, percentile in (("median", 50), ("p95", 95))}
            for key in ("signed_y", "abs_y", "rgb_mae", "abs_y_over_2_fraction")
        }} for region, series in samples.items()}
        report["comparisons"][f"{edit}_minus_{base}"] = {"summary": summary, "per_frame": samples}
    return report


def board(summary):
    files = videos_in_evidence()
    media = {label: frames(path)[[40, 100]] for label, path in files.items()}
    background, bright, pale = "#fcfbf8", "#15343b", "#42636c"
    paper = Image.new("RGB", (1720, 1130), background)
    draw = ImageDraw.Draw(paper)
    font_dir = ROOT / "research/report-fonts"
    bold = lambda size: ImageFont.truetype(font_dir / "NotoSansSC-Bold.ttf", size)
    regular = lambda size: ImageFont.truetype(font_dir / "NotoSansSC-Regular.ttf", size)

    draw.text((30, 22), "同一湿路母版的三臂对照", font=bold(52), fill=bright)
    draw.text((32, 98), "固定雨丝、飞水时序、遮挡、原声和 Hypit 设置。只改变原 H3 VAE 差值及入口补偿。", font=regular(28), fill=pale)

    def column(x, name, key):
        draw.text((x, 153), name, font=bold(32), fill=bright)
        for j, row in enumerate(media[key]):
            y = 210 + j * 266
            paper.paste(Image.fromarray(row[85:256, :, :]).resize((400, 178)), (x, y))
            draw.text((x, y + 190), ("第 40 帧，1.67 秒", "第 100 帧，4.17 秒")[j], font=regular(25), fill=pale)

    for i, (name, key) in enumerate((("母版", "master"), ("二维引导", "guide-only"),
              ("引导＋VAE", "vae-rank0"), ("引导＋VAE＋秩三", "vae-rank3"))):
        column(32 + i * 424, name, key)
    table = (
        ("实际成片配对，逐帧亮度 MAE 的时间中位", "路面核心", "写入过渡带", "胎底保护"),
        ("未补偿 VAE − 二维引导", "vae-rank0_minus_guide-only"),
        ("秩三 VAE − 未补偿 VAE", "vae-rank3_minus_vae-rank0"),
    )
    tx = (32, 877, 1181, 1485)
    for i, row in enumerate(table):
        y = 795 + i * 69
        if i != 0:
            vals = summary["comparisons"][row[1]]["summary"]
            row = (row[0], *(f"{vals[region]['abs_y']['median']:.3f}"
                            for region in ("road_core", "road_transition", "tire_contacts")))
        for x, label in zip(tx, row, strict=True):
            draw.text((x, y), label, font=(bold if i == 0 else regular)(29), fill=bright)
        draw.line((32, y + 57, 1685, y + 57), fill="#c0ccc9", width=2)
    draw.text((32, 1038), "单位为 8 位 RGB 的码值亮度代理。此例比较边际画面变化，实际观感还需要独立评价。", font=regular(28), fill=pale)
    paper.save(HERE / "rain-module-attribution.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("decode", "deliver", "verify"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.phase == "decode":
        prepare_and_decode(rain_module())
        return
    if args.phase == "deliver":
        export(rain_module())
    computed = measure()
    if args.phase == "verify":
        if computed != load(HERE / "results.json"):
            raise ValueError("Fresh public readback differs from the frozen result")
    else:
        save(HERE / "results.json", computed)
        board(computed)
    print(json.dumps({name: c["summary"] for name, c in computed["comparisons"].items()}, indent=2))


if __name__ == "__main__":
    main()

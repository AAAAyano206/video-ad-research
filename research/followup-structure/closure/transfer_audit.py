"""Independently read fixed-denominator wheel angles and two-by-two cabin media."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import audit

ARCHIVE = ROOT / ".runtime/three-case-followup/wheel"
DELIVERY = "derivative-initialized-minimal-spokes-576-both"
LUMA = np.float32([.2126, .7152, .0722])


def harmonic_readback(frames, geometry, side):
    theta = np.arange(144, dtype=np.float32)[None] * (2*np.pi/144)
    radius = np.linspace(.28, .82, 18, dtype=np.float32)[:, None]
    u, v = radius*np.cos(theta), radius*np.sin(theta)
    kernel = np.exp(5j*theta)
    moments = []
    for im, row in zip(frames, geometry, strict=True):
        pose = row[side]
        cx, cy = pose["center"]
        rx, ry = pose["axes"]
        ring = cv2.remap(im@LUMA, rx*u+pose["lean"]*ry*v+cx, ry*v+cy, cv2.INTER_LINEAR)
        moments.append((ring*kernel).mean())
    strength = np.abs(moments)
    return np.diff(np.unwrap(np.angle(moments))/5), np.minimum(strength[:-1], strength[1:])


def wheel_audit():
    report_path = ROOT/"research/three-case-followup/wheel/dual-wheel-native-delivery.json"
    report = audit.load(report_path)
    initial = ARCHIVE/DELIVERY
    final = ARCHIVE/(DELIVERY+"-cadence")
    assert audit.digest(final/"staging.json") == report["stage_geometry_binding_sha256"]
    assert audit.digest(final/"delivery-receipt.json") == report["refined_delivery_receipt_file_sha256"]
    initial_receipt = audit.load(initial/"delivery-receipt.json")
    assert initial_receipt["measurements"] == report["initial_smoothed_phase_hypit_measurements"]
    final_receipt = report["refined_delivery_receipt"]
    assert initial_receipt["source_sha256"] == final_receipt["source_sha256"]
    source, baseline, candidate = (final/"master.mp4", initial/"replacement.mp4", final/"replacement.mp4")
    media = {p.name: audit.media(p) for p in (source,)}
    media.update({"smoothed": audit.media(baseline), "cadence_aligned": audit.media(candidate)})
    assert media[source.name]["file_sha256"] == final_receipt["original"]["file_sha256"]
    assert media["smoothed"]["file_sha256"] == initial_receipt["replacement"]["file_sha256"]
    assert media["cadence_aligned"]["file_sha256"] == final_receipt["replacement"]["file_sha256"]
    assert audit.same_pcm(*media.values())
    source_gate = ARCHIVE/"output-preflight-initialized-minimal-576.json"
    assert audit.digest(source_gate) == audit.load(final/"staging.json")["source_gate_sha256"]
    geo = ARCHIVE/"screen/protected-generated-mother-initialized-minimal-576/wheel-poses.json"
    poses = audit.load(geo)["frames"]
    events = audit.load(source_gate)["independent_road_and_original_spokes"]["events"]
    measured = {}
    arm_traces = {}
    for tag, path in (("smoothed", baseline), ("cadence_aligned", candidate)):
        frames = audit.frames(path, media[tag])
        arm_traces[tag] = {side: harmonic_readback(frames, poses, side) for side in ("front", "rear")}
        del frames
    for side in ("front", "rear"):
        start = initial_receipt["measurements"][side]["original_spoke_frames"]
        tail = final_receipt["measurements"][side]["original_spoke_frames"]
        agreed = sorted(set(start) & set(tail))
        trace = {row["source_pair_start"]: row["wheels"][side]["measured_spoke_rotation_rad"]
                 for row in events if row["wheels"][side]["spoke_direction_matches"] is True}
        true = np.array([trace[i] for i in agreed])
        table = []
        per_pair = [{"source_pair_start": i, "source_step_degrees": float(np.degrees(step))}
                    for i, step in zip(agreed, true, strict=True)]
        for tag in ("smoothed", "cadence_aligned"):
            steps, strength = arm_traces[tag][side]
            assert min(strength[agreed]) >= 1.
            predicted = steps[agreed]
            error = np.degrees(np.abs(predicted-true))
            matched = predicted*true > 0
            table.append({"arm": tag, "pairs": len(agreed), "sign_matched": int(matched.sum()),
                          "angle_error_p50_deg": float(np.median(error)), "angle_error_p95_deg": float(np.percentile(error, 95))})
            for row, guess, residual, same in zip(per_pair, predicted, error, matched, strict=True):
                row[tag] = {"step_degrees": float(np.degrees(guess)), "abs_error_degrees": float(residual), "same_direction": bool(same)}
        measured[side] = {"receipt_smoothed_n": len(start), "receipt_aligned_n": len(tail), "same_frames": len(agreed),
                          "same_frame_indices": agreed, "table": table, "per_pair": per_pair}
    return {"report_sha256": audit.digest(report_path), "pose_sha256": audit.digest(geo),
            "source_gate_sha256": audit.digest(source_gate), "actual_output_metadata": media, "same_pair_readback": measured}


def frame_at(path, frame, meta):
    command = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(path), "-an",
               "-vf", f"select=eq(n\\,{frame})", "-frames:v", "1", "-threads", "1", "-pix_fmt", "rgb24",
               "-f", "rawvideo", "-"]
    plane = subprocess.check_output(command, timeout=25)
    return Image.fromarray(np.frombuffer(plane, np.uint8).reshape(meta["height"], meta["width"], 3))


def cabin_audit():
    first = ROOT/"research/quality-round/person/evidence"
    second_a = ROOT/"research/funding-pilot/person"
    second_b = ROOT/"research/transfer-validation/person/evidence"
    original_first = ROOT/"lienyu-h3-ad-workbench/cabin-reference-pilot/results/25201-empty/video.mp4"
    a1, b1 = [audit.load(first/f"whole-{letter}.json") for letter in ("a", "b")]
    a2 = audit.load(second_a/"record.json")
    b2 = audit.load(second_b/"receipt.json")
    assert a1["original_h3_master_sha256"] == b1["original_h3_master_sha256"]
    assert a2["lineage"]["original_empty_A"] == a1["original_h3_master_sha256"]
    assert a2["lineage"]["target_empty_B"] == b2["original_h3_master_sha256"]
    assert a1["original_h3_master_sha256"] != b2["original_h3_master_sha256"]
    selected = {
        "first_master": (original_first, a1["original_h3_master_sha256"]),
        "first_donor_a": (first/"whole-a.mp4", a1["hypit_output_sha256"]),
        "first_donor_b": (first/"whole-b.mp4", b1["hypit_output_sha256"]),
        "second_master": (second_a/"target-master.mp4", a2["published_artifact_sha256"]["target-master.mp4"]),
        "second_master_resize": (second_b/"master.mp4", b2["final_hypit"]["master"]["file_sha256"]),
        "second_donor_a": (second_a/"whole-person-a.mp4", a2["published_artifact_sha256"]["whole-person-a.mp4"]),
        "second_donor_b": (second_b/"candidate.mp4", b2["final_hypit"]["candidate"]["file_sha256"]),
    }
    metadata = {}
    for label, (path, expected) in selected.items():
        meta = audit.media(path)
        assert meta["file_sha256"] == expected
        metadata[label] = {"path": str(path.relative_to(ROOT)), **meta}
    for prefix in ("first", "second"):
        pocket = [v for key, v in metadata.items() if key.startswith(prefix)]
        assert audit.same_pcm(*pocket)
    assert not audit.same_pcm(metadata["first_master"], metadata["second_master"])
    stamp = 63
    pictures = {k: frame_at(path, stamp, metadata[k]) for k, (path, _) in selected.items() if "_donor_" in k}
    return {"archival_input_h3_sha256s": [a1["original_h3_master_sha256"], b2["original_h3_master_sha256"]],
            "metadata": metadata, "frame_seen": stamp, "four_coherent_clock_combinations": len(pictures)}, pictures


def figure(wheel, cabin):
    canvas = Image.new("RGB", (1260, 1170), "#f3f6f8")
    draw = ImageDraw.Draw(canvas)
    font_dir = ROOT/"research/report-fonts"
    font = lambda n: ImageFont.truetype(str(font_dir/"NotoSansSC-Regular.ttf"), n)
    bold = lambda n: ImageFont.truetype(str(font_dir/"NotoSansSC-Bold.ttf"), n)
    draw.text((22, 20), "独立双轮镜头与两母版座舱证据", font=bold(35), fill="#234454")
    draw.text((22, 70), "上：同一批可测帧对的角步误差。下：四个既有 Hypit 交付的同秒缩图。", font=font(20), fill="#36586a")
    for column, side in enumerate(("front", "rear")):
        stats = wheel["same_pair_readback"][side]
        x = 24+column*620
        label = "近侧前轮" if side == "front" else "近侧后轮"
        draw.text((x, 121), f"{label}（同 {stats['same_frames']} 对）", font=bold(25), fill="#234454")
        for i, values in enumerate(stats["table"]):
            line = 177 + i*56
            color, name = (("#bf711f", "均摊角步"), ("#1e887b", "对齐节奏"))[i]
            draw.text((x, line), name, font=font(20), fill="#36586a")
            draw.rounded_rectangle((x+120, line+4, x+120+values["angle_error_p50_deg"]*27, line+26), 5, fill=color)
            draw.text((x+345, line), f"{values['angle_error_p50_deg']:.2f}°（中位）", font=font(20), fill="#234454")
    for r, master in enumerate(("first", "second")):
        y = 350+r*325
        for c, donor in enumerate(("a", "b")):
            x = 24+c*620
            label = f"母版 {r+1} ｜ 虚构供体 {donor.upper()} ｜ 第 63 帧"
            draw.text((x,y), label, font=bold(20), fill="#234454")
            picture = cabin[f"{master}_donor_{donor}"].resize((477,318), Image.Resampling.LANCZOS)
            picture = picture.crop((0, 35, 477, 285))
            canvas.paste(picture, (x, y+37))
    draw.text((24, 1031), "保持同母版原声，两个母版的音轨分别核对。座舱仍覆盖相近固定机位。", font=font(20), fill="#36586a")
    draw.text((24, 1066), "上图以同相位可测帧对计量，完全被挡的轮面不计。", font=font(20), fill="#36586a")
    canvas.save(HERE/"archival-transfer-comparison.jpg", quality=90, subsampling=0)


def main():
    cv2.setNumThreads(1)
    wheel = wheel_audit()
    cabin, images = cabin_audit()
    figure(wheel, images)
    receipt = {"kind": "archive-reanalysis", "protocol_sha256": audit.digest(HERE/"transfer-audit-protocol.json"),
               "wheel": wheel, "cabin": cabin, "new_h3_main_model_calls": 0, "new_h3_vae_calls": 0, "new_hypit_builds": 0}
    (HERE/"archival-transfer-results.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({s: row["table"] for s, row in wheel["same_pair_readback"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()

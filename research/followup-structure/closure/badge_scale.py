"""Test real badge detail when the verified delivery has fewer spatial samples."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import audit
sys.path.insert(0, str(ROOT/"research/production-proof/badge"))
import genuine_crest as art

BANDS = {"letter": ((.067, .199), (.18, .81)), "horse": ((.450, .643), (.38, .63)),
         "bars": ((.188, .534), (.635, .871))}
THRESHOLD = {k: art.PASS[f"{k}_correlation_p10_min"] for k in BANDS}


def study(source, poses, scale, key_frames):
    height, width = source.shape[1:3]
    size = round(width*scale), round(height*scale)
    multiplier = np.float32((size[0]/width, size[1]/height))
    report, panels = [], {}
    for i, (frame, vertices) in enumerate(zip(source, poses, strict=True)):
        sample = frame if scale == 1 else cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        new_pose = ((vertices+.5)*multiplier-.5).astype(np.float32)
        reduced = art.canonical(sample, new_pose, (128, 160))
        control = art.canonical(frame, vertices, (128, 160))
        scores = {region: art.region_corr(reduced, control, *band) for region, band in BANDS.items()}
        projected_width = max(float(np.linalg.norm(new_pose[0]-new_pose[1])),
                              float(np.linalg.norm(new_pose[2]-new_pose[3])))
        report.append({"frame": i, "badge_projected_width": projected_width, **scores})
        if i in key_frames:
            panels[i] = Image.fromarray(reduced)
    stats = {k: {f"p{percentile}": float(np.percentile([row[k] for row in report], percentile))
                 for percentile in (10, 50)} for k in ["badge_projected_width", *BANDS]}
    checks = {k: stats[k]["p10"] >= v for k, v in THRESHOLD.items()}
    return {"clip_size": size, "scale": scale, "stats": stats, "archival_internal_thresholds_met": checks,
            "per_frame": report}, panels


def figure(key_frames, records, prepared):
    canvas = Image.new("RGB", (1225, 906), "#f3f6f8")
    draw = ImageDraw.Draw(canvas)
    fonts = ROOT/"research/report-fonts"
    bold = lambda n: ImageFont.truetype(str(fonts/"NotoSansSC-Bold.ttf"), n)
    font = lambda n: ImageFont.truetype(str(fonts/"NotoSansSC-Regular.ttf"), n)
    draw.text((20,17), "真实徽标远景像素敏感度", font=bold(34), fill="#234454")
    draw.text((20,66), "从同一完整成片做空间降采样，保持车标实测位置，再放大到同样画幅查看。", font=font(22), fill="#36586a")
    for j, (record, samples) in enumerate(zip(records, prepared, strict=True)):
        x = 134+215*j
        value = record["stats"]["badge_projected_width"]["p50"]
        draw.text((x, 114), f"同帧中位可用宽度 {value:.0f} px", font=bold(17), fill="#234454")
        for row, i in enumerate(key_frames):
            y = 159+225*row
            canvas.paste(samples[i].resize((145,181), Image.Resampling.BICUBIC), (x+15,y))
            if j == 0:
                draw.text((19,y+56), f"第 {i} 帧", font=font(18), fill="#36586a")
                draw.text((19,y+87), f"{i/24:.2f} 秒", font=font(18), fill="#36586a")
    draw.text((19,848), "降采样为尺寸压力诊断，同一照明和姿态；现实远景还需独立验证跟踪和可读性。", font=font(20), fill="#36586a")
    canvas.save(HERE/"badge-scale-comparison.jpg", quality=92, subsampling=0)


def main():
    cv2.setNumThreads(1)
    protocol = audit.load(HERE/"badge-scale-protocol.json")
    proof = ROOT/"research/production-proof/badge/evidence"
    receipt = audit.load(proof/"edge-review.json")
    final = proof/receipt["published_file"]
    final_meta = audit.media(final)
    assert final_meta["file_sha256"] == receipt["manifest"]["outputs"]["improved"]["file_sha256"]
    original, _donor, alpha, _lineage = art.decode_assets()
    boxes, support = art.old.track(original)
    del original
    poses = [art.prepare_planes(box, alpha)[1] for box in boxes]
    decoded = audit.frames(final, final_meta)
    results, prepared = zip(*(study(decoded, poses, s, protocol["selected_for_illustration"])
                              for s in protocol["scales"]), strict=True)
    figure(protocol["selected_for_illustration"], results, prepared)
    evidence = {"protocol_sha256": audit.digest(HERE/"badge-scale-protocol.json"), "actual_badge_delivery": final_meta,
                "internal_region_thresholds": THRESHOLD, "tests": results,
                "new_h3_main_calls": 0, "new_h3_vae_calls": 0, "new_hypit_builds": 0}
    (HERE/"badge-scale-results.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps([{"scale": r["scale"], **r["stats"], "pass": r["archival_internal_thresholds_met"]}
                      for r in results], ensure_ascii=False))


if __name__ == "__main__":
    main()

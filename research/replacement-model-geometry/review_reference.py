"""Review H3's first real white-guided reference against its frozen geometric anchor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fit_camera import FONT, TRACK, digest, fit_track, ground_track, target_geometry


def run(work, anchor, out):
    actual = work / "reference.png"
    proof = json.loads((work / "receipt.json").read_text())
    if (proof["anchor_sha256"] != digest(anchor) or proof["reference_png_sha256"] != digest(actual)
            or not proof["production_processes_unchanged"] or proof["anchor_frame"] != 31):
        raise ValueError("The actual H3 reference does not match its registered white guide.")
    frames = json.loads(TRACK.read_text())["frames"]
    _, prior = fit_track(frames, target_geometry("coupe"), 490.)
    _, target = ground_track(frames, target_geometry("sedan"), prior, 490.)
    expected_xy = target[31][2][[0, 5]] / 1.5
    # Visual re-read on the unscaled H3 PNG. Neither of these points is an
    # input to the H3 generation or to the geometric target pose fit.
    native_xy = np.array(((111., 178.5), (30., 164.)), np.float64)
    original_xy = np.array([frames[31][key]["center"] for key in ("front", "rear")]) / 1.5
    drift = native_xy - expected_xy
    source = work / "source-f031.png"
    representation = {"scope": "single 384×256 real ModelArts reference image; geometric replay screen",
                      "frame": 31, "source_kind": "original H3 FL2VA mother at f31",
                      "result_kind": "original H3 Ref2VA PNG; contact-constrained static white guide",
                      "same_target_white_before": digest(anchor), "source_png_sha256": digest(source),
                      "target_png_sha256": digest(actual), "coordinate_system": "x, y at 384x256",
                      "marking": "front then rear visible wheel centres, manual on original unscaled generated output",
                      "estimated_annotation_uncertainty_px": 2.5,
                      "source_centres": original_xy.round(2).tolist(),
                      "white_guide_centres": expected_xy.round(2).tolist(),
                      "generated_centres": native_xy.tolist(),
                      "generated_minus_white": drift.round(2).tolist(),
                      "wheel_displacement_from_white_guide_px": np.linalg.norm(drift, axis=1).round(2).tolist(),
                      "assessment": "whole sedan is in frame; generated rear wheel and scene composition shifted; not accepted for full-video reuse"}
    out.mkdir(parents=True, exist_ok=True)
    for name, file in (("early-reference.png",actual),("early-white-anchor.png",anchor)):
        shutil.copyfile(file, out / name)
    (out / "early-reference-receipt.json").write_text(json.dumps(proof,ensure_ascii=False,indent=2)+"\n")
    (out / "early-reference-review.json").write_text(json.dumps(representation,ensure_ascii=False,indent=2)+"\n")
    board=Image.new("RGB",(1210,341),"#152935")
    draw=ImageDraw.Draw(board)
    face=ImageFont.truetype(FONT,22)
    draw.text((10,10),"1.29 秒 · 白模约束后原 H3 实际出参考图",fill="white",font=face)
    for i,(path,label,xy) in enumerate(((source,"原 H3 母版",original_xy),(anchor,"接地白模引导",expected_xy),
                                        (actual,"ModelArts 原 H3 参考",native_xy))):
        x,y=10+400*i,71
        img=Image.open(path).convert('RGB')
        board.paste(img,(x,y))
        draw.text((x,41),label,fill="#dcf0f3",font=face)
        for px,py in xy:
            draw.ellipse((x+px-4,y+py-4,x+px+4,y+py+4),outline="#ffdb70",width=2)
    board.save(out/"early-h3-reference-comparison.jpg",quality=92,subsampling=0)
    print(json.dumps(representation,ensure_ascii=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--anchor',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    run(**vars(cli.parse_args()))

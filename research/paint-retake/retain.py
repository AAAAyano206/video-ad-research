"""Recombine decoded VAE paint with the same frozen source in guarded regions."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research/fresh100"))
from edit_batch import FRAME_COUNT, HEIGHT, WIDTH, MASTER_SHA256, digest, dump, read_rgb

COLORS = ("red", "blue", "green")


def restored_frames(base, candidate, body, guard):
    result = np.empty_like(base)
    support = []
    for i in range(FRAME_COUNT):
        car = Image.fromarray(body[i])
        smooth_extent = np.asarray(car.filter(ImageFilter.MaxFilter(5)).filter(
            ImageFilter.GaussianBlur(1.5)), dtype=np.float32) / 255
        # Recover high-confidence mattes only from inside the protected cores.
        # Feather the boundary and let VAE reconstruction remain at adjacent
        # painted parts, including the lamp eyebrow and arch we just repaired.
        core = Image.fromarray(guard[i]).filter(ImageFilter.MinFilter(5))
        retain = np.asarray(core.filter(ImageFilter.GaussianBlur(1.05)), dtype=np.float32) / 255
        apply = smooth_extent * (1 - retain)
        if i % 6 == 0:
            support.append(int(np.count_nonzero(apply <= .004)))
        result[i] = np.rint(base[i] + apply[...,None] * (candidate[i].astype(np.float32) - base[i])).astype(np.uint8)
    return result, support


def encode(path, frames):
    tmp = path.with_suffix(".part.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", "24", "-i", "-",
                    "-an", "-c:v", "libx264", "-threads", "2", "-preset", "fast",
                    "-crf", "10", "-pix_fmt", "yuv420p", str(tmp)],
                   input=frames.tobytes(), check=True, timeout=60)
    tmp.replace(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--master", type=Path, default=ROOT/".runtime/fresh100/sources/master.mp4")
    cli.add_argument("--parts",type=Path,required=True)
    cli.add_argument("--edge",type=Path,required=True)
    cli.add_argument("--trials",type=Path,required=True)
    cli.add_argument("--blue",type=Path)
    cli.add_argument("--blue-glass-wheels",action="store_true")
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    if digest(args.master)!=MASTER_SHA256:
        raise ValueError("Received an unexpected master")
    with np.load(args.parts,allow_pickle=False) as part,np.load(args.edge,allow_pickle=False) as edge:
        body,guard=part["car"],edge["guard"]
        blue_cores=np.maximum(part["glass"],edge["wheel_core"])
    if body.shape!=guard.shape or body.shape!=(FRAME_COUNT,HEIGHT,WIDTH) or body.dtype!=np.uint8 or guard.dtype!=np.uint8:
        raise ValueError("Unexpected shape of tracked matte")
    base=read_rgb(args.master)
    out=args.out/"variants"
    out.mkdir(parents=True,exist_ok=True)
    records={}
    for number,color in enumerate(COLORS,1):
        source=args.blue if color=="blue" and args.blue else args.trials/f"{color}-coat/hero.mp4"
        restore=blue_cores if color=="blue" and args.blue_glass_wheels else guard
        frame_rgb,keep=restored_frames(base,read_rgb(source),body,restore)
        target=out/f"variant-{number:03d}.mp4"
        encode(target,frame_rgb)
        records[color]={"vae_source_sha256":digest(source),"output_sha256":digest(target),
            "source_identical_pixels_before_encoding": int(np.all(frame_rgb==base,axis=-1).sum()),
            "frame_count":FRAME_COUNT,"dimensions":[WIDTH,HEIGHT],"source_only_support_sample_24":keep}
    dump(args.out/"retained.json",{"scope":"Stock original-H3 VAE paint combined with same time/order master in protected areas; before Hypit",
        "master_sha256":MASTER_SHA256,"parts_sha256":digest(args.parts),"edge_sha256":digest(args.edge),"blue_retention_policy":"glass and wheel cores" if args.blue_glass_wheels else "all eroded cores","colors":records})


if __name__=="__main__":
    main()

"""Verify the preregistered original H3 sources and their replay packages, then draw a source-only plate."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root, config, output):
    design = read(config)
    packets, snapshots = [], []
    for index, (scene, prompt) in enumerate(design["holdout"].items()):
        for first_seed in design["holdout_seeds"]:
            seed = first_seed + 3 * index
            name = f"{scene}-{seed}--base"
            folder = root / "results/runs" / name
            movie = folder / "video.mp4"
            receipt = read(folder / "receipt.json")
            nodes = read(folder / "request.json")["prompt"]
            package = root / "packages" / name
            manifest = read(package / "manifest.json")
            assert receipt["seed"] == seed and receipt["video_sha256"] == digest(movie)
            assert int(manifest["noise_seed"]) == seed and manifest["contains_prompt"] is False
            assert receipt["payloads"] == manifest["files"]
            assert set(manifest["files"]) == {"noise", "latent", "conditioning"}
            for entry in manifest["files"].values():
                for kind in ("tree", "tensor"):
                    assert digest(package / entry[kind + "_file"]) == entry[kind + "_sha256"]
            assert nodes["8"]["class_type"] == "LienyuH3RecordInitialNoise"
            assert nodes["90"]["class_type"] == "LienyuH3ExportConditionPackage"
            assert nodes["1"]["inputs"]["unet_name"] == "minimax_h3_fl2va_int8_convrot.safetensors"
            assert nodes["5"]["class_type"] == "MultiNPUParallelConfig" and prompt in json.dumps(nodes, ensure_ascii=False)
            streams = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-show_streams",
                                                         "-of", "json", str(movie)]))["streams"]
            v = next(x for x in streams if x["codec_type"] == "video")
            assert (v["width"], v["height"], v["avg_frame_rate"], int(v["nb_read_frames"])) == (384, 256, "24/1", 144)
            assert any(x["codec_type"] == "audio" for x in streams)
            raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(movie), "-vf", "select=eq(n\\,72)", "-frames:v","1",
                                           "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
            snapshots.append(Image.frombytes("RGB", (384, 256), raw))
            packets.append({"scene": scene, "seed": seed, "frames": 144, "video_sha256": digest(movie),
                            "manifest_sha256": digest(package / "manifest.json"), "h3_request": receipt["prompt_id"],
                            "h3_elapsed_s": receipt["elapsed_s"], "package_contains_text_prompt": False})
    assert len(packets) == 9 and len({x["h3_request"] for x in packets}) == 9
    output.mkdir(exist_ok=True)
    (output / "receipt.json").write_text(json.dumps({"scope": "source capture and artifact verification only",
        "design_sha256": digest(config), "model": "MiniMax-H3", "source_count": 9, "total_decoded_frames": 1296,
        "package_hashes_verified": 9, "formal_strict_scores": None, "cases": packets}, ensure_ascii=False, indent=2)+"\n")
    im = Image.new("RGB",(1168,806),"white")
    pen=ImageDraw.Draw(im)
    font=ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 22, index=1)
    for i,(frame,case) in enumerate(zip(snapshots,packets)):
        x=4+i%3*388; y=i//3*269
        im.paste(frame.resize((352,234)),(x+16,y))
        tag=["阴天电车场","暖光玻璃廊道","码头出口"][i//3] + "　" + str(case["seed"])
        pen.text((x+192,y+237),tag,font=font,fill="#17394A",anchor="mt")
    im.save(output/"sources.jpg",quality=94)


if __name__=="__main__":
    base=Path(__file__).resolve().parent
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cohort", type=Path, default=base/"cohort")
    cli.add_argument("--config", type=Path, default=base.parent/"experiment.json")
    cli.add_argument("--output", type=Path, default=base/"cohort"/"capture-audit")
    args=cli.parse_args()
    audit(args.cohort,args.config,args.output)

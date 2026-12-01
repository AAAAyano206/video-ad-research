"""Rebuild the archived native timelines and test strict frame isolation at their joins."""

import argparse
import gzip
import hashlib
import json
import shutil
import struct
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
BENCH = PILOT.parent
VARIANTS = ["red-red", "red-blue", "blue-red", "blue-blue"]
W, H, N = 768, 432, 144


def run(argv, **kwargs):
    return subprocess.run(list(map(str, argv)), check=True, **kwargs)


def text_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def capture(work, label, cfg):
    orig = PILOT / "results" / label
    receipt = json.loads((orig / "receipt.json").read_text())
    assert sha(orig / "final.mp4") == receipt["final"]["sha256"]
    dest = work / label
    dest.mkdir()
    # Locate a relocated checkout through recorded relative SVRun source paths.
    shots = [
        (orig / tag.attrib["from"]).resolve()
        for tag in ET.parse(orig / "ad.svrun").findall("file")
    ]
    for shot, saved in zip(shots, receipt["shots"]):
        assert sha(shot) == saved["sha256"]
    shim = dest / "ffmpeg-tap"
    shim.write_text(f"#!{sys.executable}\n" + (HERE / "tap.py").read_text())
    shim.chmod(0o755)
    text_json(dest / "tap-config.json", {"capture": str(dest), "ffmpeg": cfg.ffmpeg})
    command = [
        sys.executable,
        BENCH / "compose.py",
        *shots,
        "--output-dir",
        dest / "native",
        "--title",
        receipt["title"],
        "--width",
        str(W),
        "--height",
        str(H),
        "--fps",
        "24",
        "--hypit",
        cfg.hypit,
        "--ffmpeg",
        shim,
        "--ffprobe",
        cfg.ffprobe,
        "--timeout",
        "240",
    ]
    with (dest / "rebuild.log").open("w") as f:
        run(command, stdout=f, stderr=subprocess.STDOUT)
    rebuilt = json.loads((dest / "native/receipt.json").read_text())
    assert sha(dest / "native/ad.svml") == sha(orig / "ad.svml")
    assert rebuilt["tool_version"] == "0.3.3" and rebuilt["hypit_h3_calls"] == 0
    assert [(a["sha256"], a["timeline_frames"]) for a in receipt["shots"]] == [
        (a["sha256"], a["timeline_frames"]) for a in rebuilt["shots"]
    ]
    return rebuilt


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hypit", default=shutil.which("hypit"))
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    parser.add_argument("--ffprobe", default=shutil.which("ffprobe"))
    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="private temporary working directory",
    )
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    parser.add_argument("--stage", choices=["capture", "analyze", "all"], default="all")
    args = parser.parse_args()
    if not all(
        [args.ffmpeg, args.ffprobe, args.hypit]
        if args.stage != "analyze"
        else [args.ffmpeg, args.ffprobe]
    ):
        parser.error("Required executable missing")
    args.work_dir = args.work_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    return args


def split_pngs(folder):
    """Split the ordered Chromium capture without decoding or encoding the images."""
    files = [folder / f"slot-{j}.pngstream" for j in range(3)]
    index = 0
    with (folder / "browser.pngstream").open("rb") as source:
        for target in files:
            with target.open("wb") as out:
                for _ in range(N):
                    signature = source.read(8)
                    assert signature == b"\x89PNG\r\n\x1a\n"
                    out.write(signature)
                    while True:
                        header = source.read(8)
                        size, kind = struct.unpack(">I4s", header)
                        body = source.read(size + 4)
                        assert len(body) == size + 4
                        out.write(header + body)
                        if kind == b"IEND":
                            break
                    index += 1
        assert not source.read(1)
    assert index == 432
    return files


def encode(ffmpeg, native_args, images, output, option=None, count=432):
    args = list(native_args)
    args[args.index("-i") + 1] = str(images)
    args[args.index("-frames:v") + 1] = str(count)
    if option == "ffv1":
        args[args.index("libx264")] = "ffv1"
        for flag in ["-preset", "-crf", "-movflags"]:
            k = args.index(flag)
            del args[k : k + 2]
    if option == "keyframes":
        args[-1:-1] = ["-force_key_frames", "6,12"]
    if option == "no-lookahead":
        args[-1:-1] = ["-x264-params", "rc-lookahead=0"]
    args[-1] = str(output)
    run([ffmpeg, *args])


def frame_hashes(ffmpeg, path, png=False):
    argv = [ffmpeg, "-nostdin", "-v", "error"]
    if png:
        argv += ["-f", "image2pipe", "-framerate", "24", "-vcodec", "png"]
    out = run(
        [
            *argv,
            "-i",
            path,
            "-map",
            "0:v:0",
            "-pix_fmt",
            "rgb24",
            "-f",
            "framehash",
            "-hash",
            "sha256",
            "-",
        ],
        stdout=subprocess.PIPE,
    ).stdout.decode()
    hashes = [
        line.split(",")[-1].strip()
        for line in out.splitlines()
        if not line.startswith("#")
    ]
    assert len(hashes) == 3 * N, (path, len(hashes))
    return hashes


def ranges(ref, candidate):
    diffs = [i for i, (a, b) in enumerate(zip(ref, candidate, strict=True)) if a != b]
    return {
        "identical_frames_by_shot": [
            N - sum(j * N <= i < (j + 1) * N for i in diffs) for j in range(3)
        ],
        "changed_insert_frames_zero_based": [i - N for i in diffs if N <= i < 2 * N],
    }


def audio_hash(ffmpeg, file):
    data = run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            file,
            "-map",
            "0:a:0",
            "-c:a",
            "pcm_s16le",
            "-f",
            "s16le",
            "-",
        ],
        stdout=subprocess.PIPE,
    ).stdout
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "stereo_sample_frames": len(data) // 4,
    }


def validate_av(ffprobe, path):
    info = json.loads(
        run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                path,
            ],
            stdout=subprocess.PIPE,
        ).stdout
    )
    video, audio = info["streams"]
    assert (
        video["codec_name"] == "h264"
        and video["r_frame_rate"] == "24/1"
        and int(video["nb_frames"]) == 432
    )
    assert (
        audio["codec_name"] == "aac"
        and audio["sample_rate"] == "48000"
        and audio["channels"] == 2
    )
    assert all(abs(float(s["duration"]) - 18) < 0.0001 for s in [video, audio])
    clock = run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v",
            "-show_entries",
            "frame=best_effort_timestamp",
            "-of",
            "csv=p=0",
            path,
        ],
        stdout=subprocess.PIPE,
    ).stdout.decode()
    pts = [int(line.split(",")[0]) for line in clock.splitlines() if line.strip()]
    assert [Fraction(ts) * Fraction(video["time_base"]) for ts in pts] == [
        Fraction(i, 24) for i in range(432)
    ]
    return {
        "video": video["codec_name"],
        "audio": audio["codec_name"],
        "fps": 24,
        "frame_count": 432,
        "duration_s": 18,
        "all_presentation_timestamps_on_grid": True,
    }


def rgb_one(ffmpeg, path, frame):
    raw = run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            path,
            "-vf",
            f"select=eq(n\\,{frame})",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdout=subprocess.PIPE,
    ).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(H, W, 3)


def plot(cfg, hashes, output):
    def fonts(size):
        for file in [
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        ]:
            if Path(file).is_file():
                return ImageFont.truetype(file, size)
        raise ValueError("Install a Chinese font for the report figure")

    base = PILOT / "results" / "red-red" / "final.mp4"
    other = PILOT / "results" / "red-blue" / "final.mp4"
    fixed = [output / "exports" / f"{k}.mp4" for k in ["red-red", "red-blue"]]
    f = 287
    orig = rgb_one(cfg.ffmpeg, base, f)

    def diff(a, b):
        return np.clip(
            np.abs(a.astype("int16") - b.astype("int16")) * 32, 0, 255
        ).astype("uint8")

    orig_diff = diff(orig, rgb_one(cfg.ffmpeg, other, f))
    fixed_diff = diff(*(rgb_one(cfg.ffmpeg, p, f) for p in fixed))
    img = Image.new("RGB", (1500, 530), "white")
    draw = ImageDraw.Draw(img)
    data = [
        ("共同河景，第 144 帧", orig),
        ("连续编码，两版差异 ×32", orig_diff),
        ("独立分段，两版差异 ×32", fixed_diff),
    ]
    for j, (lab, arr) in enumerate(data):
        x = 500 * j
        pic = Image.fromarray(arr).resize((480, 270), Image.Resampling.LANCZOS)
        img.paste(pic, (x + 10, 45))
        draw.text((x + 250, 5), lab, font=fonts(29), anchor="mt", fill="#17394a")
    for i, (key, title) in enumerate(
        [
            ("browser", "浏览器原始像素"),
            ("native", "Hypit 连续 H.264"),
            ("segmented", "独立分段 + 无损拼接"),
        ]
    ):
        y = 337 + i * 58
        draw.text((10, y), title, font=fonts(28), fill="#17394a")
        a, b = hashes["red-red"][key], hashes["red-blue"][key]
        same = [a[j] == b[j] for j in range(N, 2 * N)]
        for j, x in enumerate(same):
            draw.rectangle(
                (380 + j * 6, y + 2, 385 + j * 6, y + 27),
                fill="#007a78" if x else "#d18343",
            )
        draw.text((1260, y), f"{sum(same)}/144 相同", font=fonts(27), fill="#17394a")
    img.save(output / "comparison.jpg", quality=94)


def analyze(cfg):
    out = cfg.output_dir
    if out.exists() and any(out.iterdir()):
        raise ValueError(
            f"Choose a new evidence directory to preserve prior results: {out}"
        )
    out.mkdir(parents=True, exist_ok=True)
    exports = out / "exports"
    exports.mkdir(exist_ok=True)
    index = {
        "scope": "same-template native rerender; project-level segment export after capture",
        "variants": {},
        "tool_versions": {
            "ffmpeg": run([cfg.ffmpeg, "-version"], stdout=subprocess.PIPE)
            .stdout.decode()
            .splitlines()[0],
            "ffprobe": run([cfg.ffprobe, "-version"], stdout=subprocess.PIPE)
            .stdout.decode()
            .splitlines()[0],
        },
    }
    hashes = {}
    for label in VARIANTS:
        d = cfg.work_dir / label
        print("Analyzing", label, flush=True)
        native = d / "native/final.mp4"
        archived = PILOT / "results" / label / "final.mp4"
        shots = split_pngs(d)
        args = json.loads((d / "native-encode-argv.json").read_text())
        args[-1] = "visual.mp4"
        saved = json.loads((d / "native/receipt.json").read_text())
        original = json.loads((archived.parent / "receipt.json").read_text())
        assert all(s["timeline_frames"] == N for s in saved["shots"])
        h = {
            "browser": frame_hashes(cfg.ffmpeg, d / "browser.pngstream", png=True),
            "native": frame_hashes(cfg.ffmpeg, native),
            "archive": frame_hashes(cfg.ffmpeg, archived),
        }
        assert h["native"] == h["archive"]
        for option, ext in [
            ("continuous", "mp4"),
            ("ffv1", "mkv"),
            ("keyframes", "mp4"),
            ("no-lookahead", "mp4"),
        ]:
            video = d / f"{option}.{ext}"
            encode(cfg.ffmpeg, args, d / "browser.pngstream", video, option=option)
            h[option] = frame_hashes(cfg.ffmpeg, video)
        assert h["continuous"] == h["native"], label
        for j, shot in enumerate(shots):
            encode(cfg.ffmpeg, args, shot, d / f"part-{j}.mp4", count=N)
        lst = d / "parts.txt"
        lst.write_text("".join(f"file 'part-{j}.mp4'\n" for j in range(3)))
        final = exports / f"{label}.mp4"
        run(
            [
                cfg.ffmpeg,
                "-v",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "1",
                "-i",
                lst,
                "-i",
                native,
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                final,
            ]
        )
        h["segmented"] = frame_hashes(cfg.ffmpeg, final)
        audio = audio_hash(cfg.ffmpeg, final)
        assert (
            audio == audio_hash(cfg.ffmpeg, native) == audio_hash(cfg.ffmpeg, archived)
        )
        index["variants"][label] = {
            "archived_build_id": original["build_id"],
            "fresh_build_id": saved["build_id"],
            "native_operations": len(saved["executed_local_operations"]),
            "source_hashes": [s["sha256"] for s in saved["shots"]],
            "svml_sha256": sha(d / "native/ad.svml"),
            "captured_png_stream_sha256": sha(d / "browser.pngstream"),
            "native_encoder_arguments": args,
            "archive_matches_rerender_rgb_frames": 432,
            "reencode_matches_native_rgb_frames": 432,
            "pcm": audio,
            "output": validate_av(cfg.ffprobe, final),
            "segmented_shas": [sha(d / f"part-{j}.mp4") for j in range(3)],
            "export_sha256": sha(final),
            "export_bytes": final.stat().st_size,
            "native_bytes": native.stat().st_size,
        }
        hashes[label] = h
    base = hashes["red-red"]
    index["vs_red_red"] = {
        k: {phase: ranges(base[phase], v[phase]) for phase in base}
        for k, v in hashes.items()
        if k != "red-red"
    }
    for label in VARIANTS[1:]:
        row = index["vs_red_red"][label]
        assert row["browser"]["identical_frames_by_shot"][1] == 144
        assert row["ffv1"]["identical_frames_by_shot"][1] == 144
        assert (
            row["segmented"]["identical_frames_by_shot"]
            == row["browser"]["identical_frames_by_shot"]
        )
        assert row["native"]["identical_frames_by_shot"][1] == (
            144 if label.endswith("red") else 114
        )
    assert len({v["segmented_shas"][1] for v in index["variants"].values()}) == 1
    assert len({v["pcm"]["sha256"] for v in index["variants"].values()}) == 1
    text_json(out / "receipt.json", index)
    with gzip.open(out / "frame-hashes.json.gz", "wt", encoding="utf-8") as f:
        json.dump(hashes, f)
    plot(cfg, hashes, out)
    return index


if __name__ == "__main__":
    cfg = get_args()
    cfg.work_dir.mkdir(exist_ok=True, parents=True)
    if cfg.stage in ["capture", "all"]:
        for label in VARIANTS:
            capture(cfg.work_dir, label, cfg)
    if cfg.stage in ["analyze", "all"]:
        analyze(cfg)

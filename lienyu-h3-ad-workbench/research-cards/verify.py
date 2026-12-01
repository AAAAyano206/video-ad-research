"""Compare frozen card predictions to real native red and blue browser frames."""

import argparse
import hashlib
import json
import struct
import subprocess
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"


def read(path):
    return json.loads(path.read_text())


def reader(path):
    with path.open("rb") as f:
        while lead := f.read(8):
            if lead != b"\x89PNG\r\n\x1a\n":
                raise ValueError("invalid browser PNG")
            png = bytearray(lead)
            while True:
                header = f.read(8)
                size, kind = struct.unpack(">I4s", header)
                data = f.read(size + 4)
                if len(data) != size + 4:
                    raise EOFError("truncated browser stream")
                png.extend(header)
                png.extend(data)
                if kind == b"IEND":
                    break
            with Image.open(BytesIO(png)) as frame:
                if frame.size != (768, 432):
                    raise ValueError(f"incorrect frame size {frame.size}")
                yield frame.convert("RGB")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def match(pred, truth):
    expected = set(range(*pred))
    seen = set(truth)
    return {
        "predicted_first_and_end": pred,
        "correctly_scheduled": len(expected & seen),
        "unnecessary": len(expected - seen),
        "missed": len(seen - expected),
        "unnecessary_frames": sorted(expected - seen),
        "missed_frames": sorted(seen - expected),
    }


def chart(dst, frames, scores, changed):
    fig = Image.new("RGB", (1510, 768), "white")
    d = ImageDraw.Draw(fig)
    font = ImageFont.truetype(FONT, 27, index=1)
    small = ImageFont.truetype(FONT, 22, index=1)
    for j, idx in enumerate((275, 276, 281, 287)):
        x = 147 + j * 338
        d.text((x, 10), f"第 {idx} 帧", font=font, fill="#193e49")
        for i, im in enumerate(frames[idx]):
            fig.paste(
                im.resize((328, 184), Image.Resampling.LANCZOS), (x, 47 + i * 190)
            )
    d.text((11, 117), "红车收尾", font=small, fill="#1a555b")
    d.text((11, 307), "蓝车收尾", font=small, fill="#1a555b")
    x = 386
    rows = (
        ("实测需要更新", set(changed), None),
        (
            "参数化卡的预测",
            set(range(*scores["parameterized"]["predicted_first_and_end"])),
            scores["parameterized"],
        ),
        (
            "照抄上次叠化的帧号",
            set(
                range(
                    *scores["copied_previous_frame_constant"]["predicted_first_and_end"]
                )
            ),
            scores["copied_previous_frame_constant"],
        ),
        (
            "沿用硬切的重编规则",
            set(range(*scores["hard_cut_rule_misapplied"]["predicted_first_and_end"])),
            scores["hard_cut_rule_misapplied"],
        ),
    )
    truth = set(changed)
    for i, (label, selected, result) in enumerate(rows):
        y = 455 + 53 * i
        d.text((14, y - 4), label, font=font, fill="#1e414b")
        for j in range(420):
            color = (
                "#d46b35"
                if j in truth - selected
                else "#d4a235"
                if j in selected - truth
                else "#09786e"
                if j in selected
                else "#dee7e7"
            )
            d.rectangle((x + 2 * j, y, x + 2 * j + 1, y + 24), fill=color)
        summary = (
            f"{len(truth)} 帧"
            if result is None
            else f"漏 {result['missed']} 帧　多 {result['unnecessary']} 帧"
        )
        d.text((1252, y - 2), summary, font=small, fill="#23444f")
    d.text(
        (14, 688),
        "绿色表示应更新且已选中；黄色表示多算；橙色表示漏算。每一列为一帧。",
        font=small,
        fill="#334e56",
    )
    fig.save(dst, quality=94, subsampling=0)


def verify(native):
    prediction = read(OUT / "prediction.json")
    person = read(OUT / "fresh-executor.json")
    assert read(OUT / "before-build.json")["prediction_sha256"] == digest(
        OUT / "prediction.json"
    )
    assert read(OUT / "before-build.json")["executor_sha256"] == digest(
        OUT / "fresh-executor.json"
    )
    dirs = [native / n for n in ("red-tail", "blue-tail")]
    for folder in dirs:
        assert digest(folder / "ad.svml") == prediction["source_template_sha256"]
    paths = [d / "browser.pngstream" for d in dirs]
    changed = []
    sample = {}
    n = 0
    for i, (red, blue) in enumerate(
        zip(reader(paths[0]), reader(paths[1]), strict=True)
    ):
        n += 1
        if red.tobytes() != blue.tobytes():
            changed.append(i)
        if i in (275, 276, 281, 287):
            sample[i] = (red, blue)
    assert n == 420
    scores = {k: match(v, changed) for k, v in prediction["predictions"].items()}
    if not person["eligible"]:
        raise ValueError("executor abstained")
    scores["fresh_executor"] = match([person["first"], person["end"]], changed)
    native_audio = []
    for d in dirs:
        native_audio.append(
            subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(d / "final.mp4"),
                    "-map",
                    "0:a:0",
                    "-c:a",
                    "pcm_s16le",
                    "-f",
                    "hash",
                    "-hash",
                    "sha256",
                    "-",
                ],
                text=True,
            ).strip()
        )
    assert native_audio[0] == native_audio[1]
    provenance = {
        str(p.relative_to(HERE)): digest(p)
        for p in [
            *paths,
            OUT / "prediction.json",
            OUT / "before-build.json",
            OUT / "fresh-executor.json",
            HERE / "library/tail-visual-range-v2.json",
        ]
    }
    record = {
        "condition": "2 new actual Hypit builds with a half-second dissolve, archived original H3 source material; no new H3 generation",
        "frames": n,
        "changed_pixels_in_frame_indices": changed,
        "agreements": scores,
        "audio_hashes": native_audio,
        "scope_controls": prediction["negative_controls"],
        "source_digests": provenance,
        "interpretation": "One held-out transition duration, same source assets. Counts are scheduled frame differences, not time or cost saved. "
        "Tests on alternate version, sound change and digest mismatch are simulated scope checks, not native builds.",
    }
    (OUT / "score.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n"
    )
    chart(OUT / "comparison.jpg", sample, scores, changed)
    for k, s in scores.items():
        print(k, s["predicted_first_and_end"], s["missed"], s["unnecessary"])


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("native", type=Path)
    parsed = args.parse_args()
    verify(parsed.native.resolve())

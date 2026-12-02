"""Make stills from the delivered videos and verify the portable archive's receipts."""

import argparse
from io import BytesIO
import hashlib
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont


def frame(file, second, size):
    body = subprocess.check_output([
        "ffmpeg", "-v", "error", "-ss", str(second), "-i", str(file), "-frames:v", "1",
        "-f", "image2pipe", "-c:v", "png", "-threads", "1", "-",
    ])
    with Image.open(BytesIO(body)) as image:
        return image.convert("RGB").resize(size, Image.Resampling.LANCZOS)


def font(size):
    return ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", size, index=1)


def canvas(title, subtitle, size):
    image = Image.new("RGB", size, "#f4f6f3")
    draw = ImageDraw.Draw(image)
    draw.text((26, 20), title, font=font(43), fill="#123f40")
    draw.text((26, 78), subtitle, font=font(25), fill="#536763")
    return image, draw


def tile(image, draw, file, text, second, x, y, width):
    draw.text((x, y), text, font=font(22), fill="#143d40")
    image.paste(frame(file, second, (width, width * 2 // 3)), (x, y + 31))


def verify(work):
    file = work / "batch.zip"
    with ZipFile(file) as package:
        assert package.testzip() is None
        manifest = json.loads(package.read("manifest.json"))
        rows = manifest["variants"]
        assert manifest == json.loads((work / "manifest.json").read_text())
        digest = lambda payload: hashlib.sha256(payload).hexdigest()
        assert digest(package.read("master.mp4")) == manifest["master_sha256"]
        assert all(digest(package.read(row["file"])) == row["file_sha256"] for row in rows)
        assert len(package.infolist()) == len(rows) + 4
    assert len({r["picture_sha256"] for r in rows}) == len(rows) == 50
    assert len({(r["vehicle_id"], r["paint_id"], r["environment_id"]) for r in rows}) == 50
    assert {(r["seconds"], r["fps"], r["facts"]["frames"]) for r in rows} == {(15, 24, 360)}
    assert len({r["facts"]["camera_sha256"] for r in rows}) == 1
    assert hashlib.sha256((work / "story-camera.json").read_bytes()).hexdigest() == rows[0]["facts"]["camera_sha256"]
    assert len({r["facts"]["audio_pcm_sha256"] for r in rows}) == 1
    assert all(r["quality"]["technical_pass"] for r in rows)
    return manifest


def make_boards(work, target, manifest):
    master = work / "master.mp4"
    rows = manifest["variants"]
    image, draw = canvas("母版的停车绕拍时间线", "一条车保持停驻的 H3 原片。逐个时点观察尾部、远侧车身到完整侧面的变化。", (1500, 819))
    for i, second in enumerate((0.5, 3, 5, 8, 12, 14.5)):
        tile(image, draw, master, f"{second:g} 秒", second, 26+(i%3)*490, 134+(i//3)*336, 468)
    image.save(target / "master-timeline.jpg", quality=93)

    image, draw = canvas("同一剧情的三个时点，母版与两条变体", "每列对应相同时间。观察车辆保持停驻，摄影机由尾部斜侧走向侧面。", (1520, 1060))
    samples = [(master, "H3 母版"), (work / rows[22]["file"], "红皮卡／展厅"),
               (work / rows[23]["file"], "红皮卡／海岸")]
    for row, (clip, label) in enumerate(samples):
        for col, second in enumerate((0.5, 5, 14.5)):
            tile(image, draw, clip, f"{label}　{second:g} 秒", second, 26 + col*492, 128 + row*304, 406)
    image.save(target / "paired-timeline.jpg", quality=94)

    image, draw = canvas("同一镜头第 8 秒，实际替换哪些画面内容", "车辆停驻、摄影机轨迹、片长和原声沿用同一套设置。缩略图来自实际成片。", (1750, 964))
    groups = [
        ("固定深蓝和展厅，逐一换车身", [0, 10, 20, 30, 40], "vehicle"),
        ("固定轿跑和展厅，逐一换漆色", [0, 2, 4, 6, 8], "paint"),
        ("固定红色皮卡，切换两个环境", [22, 23], "environment"),
    ]
    for i, (label, indices, key) in enumerate(groups):
        top = 126 + i * 276
        draw.text((26,top), label, font=font(27), fill="#164e4d")
        for j, index in enumerate(indices):
            row = rows[index]
            tile(image, draw, work / row["file"], f'{row["index"]:02d}  {row[key]}', 8, 26+j*343, top+39, 304)
    image.save(target / "comparison.jpg", quality=94)

    image, draw = canvas("五种车身 × 五种车漆 × 两个环境", "所有 50 份成片同取第 8 秒。相邻两列为同一车身和车色的展厅、海岸对照。", (2160, 1000))
    for i, row in enumerate(rows):
        text = f'{i+1:02d} {row["vehicle"]}/{row["paint"]}'
        tile(image, draw, work / row["file"], text, 8, 24 + (i%10)*213, 130 + (i//10)*172, 201)
    image.save(target / "catalog.jpg", quality=91)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    manifest = verify(args.work)
    if not args.target.is_dir():
        args.target.mkdir(parents=True)
    make_boards(args.work, args.target, manifest)
    print(f'{manifest["count"]} files, {sum(r["facts"]["frames"] for r in manifest["variants"])} frames, {manifest["local_render_seconds"]} s')

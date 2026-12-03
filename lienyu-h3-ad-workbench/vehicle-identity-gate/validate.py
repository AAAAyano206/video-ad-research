"""Exercise order admission, render the admitted reference sequence and audit the export."""
import json
import subprocess
import io
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageStat

from gate import HERE, assess_order, file_digest

OUT = HERE / "results"
CATALOG = "tesla-model3-performance-2024"
VIEWS = ("front-three-quarter", "rear-three-quarter")
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"
SIZE = (768, 432)
FPS = 24
SHOT_FRAMES = 48


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def source(name, start=None, end=None, role="vehicle"):
    asset = HERE / "references" / f"{name}.jpg"
    if name == "master":
        asset = HERE.parents[1] / ".research-archive/automotive-ad-prompt-demo/media/red-red.mp4"
    shot = {"asset": asset, "role": role}
    if start is not None:
        shot.update(start_frame=start, end_frame=end)
    return shot


def recipe(target, shots, color=None, views=()):
    return dict(target_sku=target, shots=shots, hero_finish=color, required_views=views)


def validate_gate(temp):
    front, rear, badge = (source(s) for s in ("red-front", "red-rear", "red-badge"))
    river = source("master", 144, 288, "non_vehicle")
    unseen = temp / "new-encode.jpg"
    with Image.open(front["asset"]) as image:
        image.save(unseen, quality=72)
    cases = [
        ("approved_red_views", "pass", recipe(CATALOG, [front, badge, rear], "red", VIEWS)),
        ("approved_red_views_with_river", "pass", recipe(CATALOG, [front, river, rear], "red", VIEWS)),
        ("same_sku_different_paint", "reject", recipe(CATALOG, [source("grey-front"), rear], "red", VIEWS)),
        ("same_year_red_other_trim", "reject", recipe(CATALOG, [source("red-long-range"), rear], "red", VIEWS)),
        ("old_wing_to_rectangular_lights", "reject", recipe("research-showroom-wing",
         [source("master", 0, 144), river, source("master", 288, 432)], "red")),
        ("known_source_cut_into_two_windows", "pass", recipe("research-showroom-wing",
         [source("master", 0, 72), river, source("master", 72, 144)], "red")),
        ("car_mislabeled_as_insert", "reject", recipe(CATALOG,
         [front, source("master", 288, 432, "non_vehicle"), rear], "red", VIEWS)),
        ("detail_only", "review", recipe(CATALOG, [badge], "red")),
        ("unregistered_reencode", "review", recipe(CATALOG, [dict(asset=unseen, role="vehicle"), rear], "red", VIEWS)),
        ("one_window_crosses_two_identities", "review", recipe("research-showroom-wing", [source("master", 0, 432)])),
        ("missing_rear_angle", "review", recipe(CATALOG, [front, badge], "red", VIEWS)),
        ("model_only_no_finish_promise", "pass", recipe(CATALOG, [source("white-front"), rear], None, VIEWS)),
        ("unknown_product", "review", recipe("never-registered", [front, rear], "red", VIEWS)),
    ]
    results = []
    for name, expected, job in cases:
        actual = assess_order(**job)
        if actual["status"] != expected:
            raise ValueError((name, expected, actual))
        results.append({"case": name, "expected": expected, **actual})
    dump(OUT / "gate-cases.json", results)
    if results[0]["status"] != "pass":
        raise ValueError("The reference order cannot be released")
    return [front, badge, rear]


def make_plate(source_path):
    with Image.open(source_path) as image:
        rgb = ImageOps.contain(image.convert("RGB"), SIZE, method=Image.Resampling.LANCZOS)
    plate = Image.new("RGB", SIZE, "#17242a")
    plate.paste(rgb, ((SIZE[0] - rgb.width) // 2, (SIZE[1] - rgb.height) // 2))
    return plate


def render_verify(shots):
    plates = [make_plate(shot["asset"]) for shot in shots]
    movie = OUT / "reference-order.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
           "768x432", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-crf", "18",
           "-pix_fmt", "yuv420p", "-movflags", "faststart", str(movie)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for plate in plates:
            frame = plate.tobytes()
            for _ in range(SHOT_FRAMES):
                proc.stdin.write(frame)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("FFmpeg failed")
    # Compare every decoded frame with its intended plate, independent of the asset metadata.
    from PIL import ImageChops
    nbytes = SIZE[0] * SIZE[1] * 3
    means = []
    max_mae = 5  # 8-bit RGB units, fixed before the technical comparison.
    with subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(movie), "-f", "rawvideo",
                           "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE) as proc:
        for plate in plates:
            per_shot = []
            for _ in range(SHOT_FRAMES):
                raw = proc.stdout.read(nbytes)
                frame = Image.frombytes("RGB", SIZE, raw)
                per_shot.append(sum(ImageStat.Stat(ImageChops.difference(frame, plate)).mean) / 3)
            means.append(max(per_shot))
        if proc.stdout.read(1) or proc.wait():
            raise ValueError("Unexpected frame count or decoder error")
    if max(means) > max_mae:
        raise ValueError("Rendered reference sequence differs from its selected inputs")
    dump(OUT / "reference-render.json", dict(type="CC BY 3.0 reference stills in a six-second sequence",
         seconds=6, fps=FPS, audio=False, size=SIZE, frames=SHOT_FRAMES*len(plates), h3_calls=0,
         sources=[dict(file=Path(s["asset"]).name, sha256=file_digest(s["asset"])) for s in shots],
         source_license="https://creativecommons.org/licenses/by/3.0/", creator="iMoD Official",
         max_rgb_mae_per_shot=means, frozen_mae_threshold=max_mae, sha256=file_digest(movie)))


def comparison(shots):
    font_path = FONT
    if not Path(font_path).exists():
        font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font = lambda s: ImageFont.truetype(font_path, s)
    im = Image.new("RGB", (1510, 800), "white")
    d = ImageDraw.Draw(im)
    d.text((22, 10), "订单要求同一款红车：先核源素材，再验实际成片", fill="#153f48", font=font(42))
    d.text((24, 78), "已确认来源的 2024 Model 3 Performance　红漆、前侧与后侧齐全", fill="#12635b", font=font(29))
    top = [("前侧：灯组与两侧导流口", shots[0]), ("近景：后盖装饰标识", shots[1]), ("后侧：尾灯与侧窗轮廓", shots[2])]
    for idx, (label, shot) in enumerate(top):
        x=22+idx*497
        tile=ImageOps.pad(Image.open(shot["asset"]).convert("RGB"),(479,236),color="#eef2f3")
        im.paste(tile,(x,128));d.text((x,372),label,fill="#293f46",font=font(24))
    d.text((22, 437), "旧 H3 母版：相同红漆仍会接错车", fill="#993e33", font=font(32))
    for idx,(frame,label) in enumerate([(65,"开场：高位尾翼、圆尾灯"),(367,"收尾：矩形尾灯，车窗也不同")]):
        p=subprocess.check_output(["ffmpeg","-v","error","-i",str(source("master")["asset"]),"-vf",f"select=eq(n\\,{frame})",
            "-frames:v","1","-f","image2pipe","-c:v","png","-"])
        tile=ImageOps.pad(Image.open(io.BytesIO(p)),(415,205),color="white")
        x=23+idx*440;im.paste(tile,(x,494));d.text((x,705),label,font=font(22),fill="#293f46")
    d.multiline_text((925,503),"指定款素材：前、后、局部可入组\n错车归档：在组片前拦截\n未知生成镜头：等待身份复核",font=font(25),fill="#23444d",spacing=15)
    d.text((22,758),"上排影像 iMoD Official（CC BY 3.0，缩放并添加说明）　原视频 youtu.be/Lr1FdX7Pi5o　许可 creativecommons.org/licenses/by/3.0/",font=font(19),fill="#486067")
    im.save(OUT/"comparison.jpg",quality=92)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        temp=Path(directory)
        shots=validate_gate(temp)
        render_verify(shots)
        comparison(shots)

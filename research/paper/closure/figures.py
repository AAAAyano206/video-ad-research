"""Draw paired codec and rank evidence for the paint manuscript."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from forest_projection import HERE, ROOT, WORK, forest, load

FONTS = ROOT / "research/report-fonts"
INK, MUTE, LINE = "#173344", "#446576", "#cedde1"
GREEN, BLUE, ORANGE, GRAY = "#0a6d66", "#2f607f", "#a74d25", "#637e89"


def font(size, bold=False):
    return ImageFont.truetype(str(FONTS / ("NotoSansSC-Bold.ttf" if bold else "NotoSansSC-Regular.ttf")), size)


def header(height, title, detail):
    image = Image.new("RGB", (1560, height), "#ffffff")
    draw = ImageDraw.Draw(image)
    draw.text((46, 27), title, font=font(43, True), fill=INK)
    draw.text((48, 94), detail, font=font(24), fill=MUTE)
    return image, draw


def axis(draw, left, top, width, height, values, max_value, series, *, limit=None):
    x0, y0 = left, top + height
    sx = width / (len(values) - 1)

    def y(value):
        return y0 - height * value / max_value

    for tick in range(int(max_value) + 1):
        at = y(tick)
        draw.line((x0, at, left + width, at), fill=LINE, width=1)
        draw.text((x0 - 15, at), str(tick), font=font(19), fill=MUTE, anchor="rm")
    if limit is not None:
        for x in range(x0, x0 + width, 19):
            draw.line((x, y(limit), min(x + 10, x0 + width), y(limit)), fill=ORANGE, width=2)
    for index, value in enumerate(values):
        draw.text((x0 + index * sx, y0 + 8), str(value), font=font(21), fill=MUTE, anchor="mt")
    for color, points in series:
        points = [(x0 + index * sx, y(value)) for index, value in enumerate(points)]
        draw.line(points, fill=color, width=6)
        for x, yy in points:
            draw.ellipse((x - 6, yy - 6, x + 6, yy + 6), fill=color)


def codec():
    cases = load(HERE / "codec-results.json")["cases"]
    image, draw = header(840, "固定原生画面后，压缩与入画闪变可以分别检验",
                         "固定 384×256、144 帧和原声；两母版、四种固定 RGB 输入、8 种编码配置")
    names = ("林间·修后", "海岸·宝石红 001", "海岸·海松青 075")
    palette = (GREEN, BLUE, GRAY)
    keys = ("forest-repaired", "coast-001", "coast-075")
    for mode, x, title in (("yuv420p", 98, "4:2:0 色度采样"), ("yuv444p", 840, "4:4:4 色度采样")):
        draw.text((x - 44, 153), title, font=font(29, True), fill=INK)
        draw.text((x - 44, 199), "编辑区外 RGB 均差 P95（8 位级）", font=font(22), fill=MUTE)
        values = (0, 8, 16, 24)
        series = [(color, [cases[key]["profiles"][f"{mode}-crf{v}"]["outside_frame_rgb_p95"]
                           for v in values]) for color, key in zip(palette, keys, strict=True)]
        axis(draw, x, 257, 570, 260, values, 4, series, limit=1.25)
        draw.text((x + 590, 533), "CRF", font=font(20), fill=MUTE)
    for n, (color, label) in enumerate(zip(palette, names, strict=True)):
        x = 90 + 270 * n
        draw.line((x, 584, x + 37, 584), fill=color, width=6)
        draw.text((x + 48, 584), label, font=font(23), fill=INK, anchor="lm")
    draw.line((915, 584, 952, 584), fill=ORANGE, width=4)
    draw.text((970, 584), "林间冻结门槛 1.25", font=font(23), fill=INK, anchor="lm")
    draw.rounded_rectangle((46, 633, 1510, 794), 16, fill="#edf4f5")
    draw.text((67, 647), "林间同一编码臂，4:4:4 / CRF 0", font=font(24, True), fill=INK)
    draw.text((67, 698), "入画修前：色跳峰 49，9/10 项通过。修后：色跳峰 11，10/10 项通过。", font=font(24), fill=INK)
    draw.text((67, 743), "固定修后画面改 4:2:0 / CRF 8 后，色跳峰 9，编辑区外误差 1.388，过 9/10 项。", font=font(24), fill=INK)
    image.save(HERE / "fixed-codec-profiles.png", optimize=True)


def crop_frame(path, frame, region, box):
    picture = Image.fromarray(forest.read(path)[frame]).crop(region)
    return picture.resize(box, resample=Image.Resampling.LANCZOS)


def rank():
    report = load(HERE / "forest-projection.json")
    image, draw = header(905, "同一林间母版的入口秩消融",
                         "原 H3 原权重解码。固定母版与引导、原声及后处理，同批 Hypit 交付")
    choices = ("0", "1", "3", "6")
    for index, arm in enumerate(choices):
        x = 46 + index * 369
        result = report["hypit_outputs"][arm]["actual_hypit_metrics"]
        rmse = report["evidence"]["ranks"][arm]["held_activation_rmse"]
        clip = WORK / f"rank-group/delivery/variants/variant-{index + 1:03}.mp4"
        draw.rounded_rectangle((x, 153, x + 342, 308), 14, fill="#edf4f5")
        title = "关闭入口补偿" if arm == "0" else f"秩 {arm}"
        draw.text((x + 15, 165), title, font=font(26, True), fill=INK)
        draw.text((x + 15, 213), f"入口 RMSE  {rmse:.6f}", font=font(23), fill=MUTE)
        draw.text((x + 15, 258), f"成片色跳峰  {result['paint_relative_color_flicker_max']:.1f}", font=font(23), fill=GREEN)
        for row, (frame, crop) in enumerate(((17, (0, 141, 84, 230)), (96, (90, 125, 330, 222)))):
            if row == 0:
                shot = crop_frame(clip, frame, crop, (208, 224))
                image.paste(shot, (x + 67, 363))
            else:
                shot = crop_frame(clip, frame, crop, (342, 138))
                image.paste(shot, (x, 666))
    draw.text((46, 322), "第 17 帧（0.708 秒），车鼻刚刚入画", font=font(22, True), fill=MUTE)
    draw.text((46, 625), "第 96 帧（4.000 秒），车门和后翼子板", font=font(22, True), fill=MUTE)
    draw.text((46, 841), "入口误差在同一组 344 个留出单元上计算，成片色跳峰由实际交付视频测得。", font=font(23), fill=MUTE)
    image.save(HERE / "forest-projection.png", optimize=True)


if __name__ == "__main__":
    codec()
    rank()

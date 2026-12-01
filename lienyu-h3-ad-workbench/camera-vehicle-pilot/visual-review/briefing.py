"""Show the same three times and independently observed motion for four paired instructions."""

import json

from figure import ARMS, CAM, CAR, FONT, ROOT
from PIL import Image, ImageDraw, ImageFont


def make():
    score = json.loads((ROOT / "score.json").read_text())
    row_data = {v["arm"]: v for v in score["per_clip"] if v["seed"] == 24102}
    fig = Image.new("RGB", (1460, 866), "white")
    d = ImageDraw.Draw(fig)
    larger = ImageFont.truetype(FONT, 28, index=1)
    small = ImageFont.truetype(FONT, 25, index=1)
    for pos, head in (
        (13, "生成指令"),
        (183, "第 0 帧"),
        (495, "第 72 帧"),
        (805, "第 143 帧"),
        (1135, "整段画面判读"),
    ):
        d.text((pos, 9), head, font=larger, fill="#15545B")
    for i, (arm, meaning) in enumerate(ARMS):
        r = row_data[arm]
        y = 56 + i * 201
        car, cam = meaning.split("、")
        d.text((15, y + 48), car, font=small, fill="#164b54")
        d.text((15, y + 86), cam, font=small, fill="#164b54")
        with Image.open(ROOT / "blind" / r["blind_id"] / "overview.jpg") as overview:
            for j, idx in enumerate((0, 6, 11)):
                rr, cc = divmod(idx, 4)
                x0 = cc * 256
                y0 = rr * 192 + 21
                crop = overview.crop((x0, y0, x0 + 256, y0 + 171)).resize(
                    (288, 192), Image.Resampling.LANCZOS
                )
                fig.paste(crop, (179 + j * 311, y))
        label = CAR[r["observed"]["car"]]
        if r["observed"]["car"] == "other" and arm == "parked":
            label = "先行驶，后停住"
        d.text((1133, y + 47), label, font=small, fill="#1b343d")
        d.text((1133, y + 85), CAM[r["observed"]["camera"]], font=small, fill="#1b343d")
        ok = r["pass"]["joint"]
        d.text(
            (1133, y + 123),
            "共同满足" if ok else "未共同满足",
            font=small,
            fill="#107569" if ok else "#995b2a",
        )
    fig.save(ROOT / "briefing.jpg", quality=94, subsampling=0)


if __name__ == "__main__":
    make()

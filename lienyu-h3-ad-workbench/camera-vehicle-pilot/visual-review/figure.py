"""Illustrate independently observed car and camera axes for all twelve clips."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent / "results"
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"
ARMS = (
    ("parked", "车停、相机固定"),
    ("forward", "车前进、相机固定"),
    ("reverse", "车倒退、相机固定"),
    ("dolly", "车停、相机后撤"),
)
CAR = {
    "parked": "车停",
    "forward": "车前进",
    "reverse": "车倒退",
    "other": "其他车动",
    "uncertain": "车动难辨",
}
CAM = {
    "fixed": "机位固定",
    "withdraw": "机位后撤",
    "other": "其他运镜",
    "uncertain": "运镜难辨",
}


def draw_grid():
    score = json.loads((ROOT / "score.json").read_text())
    rows = {(p["seed"], p["arm"]): p for p in score["per_clip"]}
    fig = Image.new("RGB", (1350, 745), "white")
    d = ImageDraw.Draw(fig)
    f = ImageFont.truetype(FONT, 27, index=1)
    small = ImageFont.truetype(FONT, 22, index=1)
    for col, (_, label) in enumerate(ARMS):
        d.text((105 + col * 313, 12), label, font=f, fill="#15454e")
    for row, seed in enumerate((24101, 24102, 24103)):
        y = 59 + row * 222
        d.text((8, y + 48), "种子", font=small, fill="#184a50")
        d.text((8, y + 80), str(seed), font=small, fill="#184a50")
        for col, (arm, _) in enumerate(ARMS):
            x = 105 + col * 313
            rec = rows[(seed, arm)]
            v = rec["observed"]
            with Image.open(ROOT / "blind" / rec["blind_id"] / "overview.jpg") as board:
                # Seventh thumbnail on the four-column board is source frame 72.
                pic = board.crop((512, 213, 768, 384)).resize(
                    (270, 180), Image.Resampling.LANCZOS
                )
                fig.paste(pic, (x, y))
            d.rectangle(
                (x, y + 180, x + 270, y + 185),
                fill="#137a70" if rec["pass"]["joint"] else "#b16a31",
            )
            d.text(
                (x, y + 187),
                f"{CAR[v['car']]} · {CAM[v['camera']]}",
                font=small,
                fill="#18353b",
            )
    d.text(
        (15, 719),
        "固定展示第 72 帧；下方为全片判读。绿色为所有约定均满足，橙色含不满足或无法确认。",
        font=small,
        fill="#455b61",
    )
    fig.save(ROOT / "qualification.jpg", quality=94, subsampling=0)


if __name__ == "__main__":
    draw_grid()

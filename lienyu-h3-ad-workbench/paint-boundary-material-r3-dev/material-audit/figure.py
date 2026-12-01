"""Make the source evidence behind the observed material errors inspectable."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent / "results"
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"


def create():
    data = json.loads((OUT / "score.json").read_text())
    sites = sorted(data["source_points"], key=lambda x: x["id"])
    groups = (("added_glass", "车窗边"), ("added_wheels", "车轮边"))
    priority = ("physical_part", "background", "uncertain", "unresolved", "paint")
    texts = {
        "paint": "两人均判为漆面",
        "physical_part": "两人均判为非漆部件",
        "background": "两人均判为背景",
        "uncertain": "两人均无法辨认",
        "unresolved": "两人意见不同",
    }
    font = ImageFont.truetype(FONT, 25, index=1)
    small = ImageFont.truetype(FONT, 21, index=1)
    fig = Image.new("RGB", (1140, 640), "white")
    draw = ImageDraw.Draw(fig)
    draw.text((20, 12), "同样位于边沿的红色点，材料可能不同", font=font, fill="#103e45")
    for row, (group, title) in enumerate(groups):
        sel = [p for p in sites if p["group"] == group]
        positive = next((p for p in sel if p["material"] == "paint"), None)
        others = sorted(
            (p for p in sel if p != positive),
            key=lambda p: (priority.index(p["material"]), p["id"]),
        )
        for col, p in enumerate(
            filter(None, (positive, others[0] if others else None))
        ):
            number = int(p["id"][1:]) - 1
            page, cell = divmod(number, 6)
            rr, cc = divmod(cell, 2)
            with Image.open(OUT / "panels" / f"sheet-{page + 1:02d}.png") as full:
                crop = full.crop(
                    (412 * cc, 194 * rr, 412 * (cc + 1), 194 * (rr + 1))
                ).resize((538, 253))
            x = 15 + col * 555
            y = 53 + row * 289
            draw.text(
                (x, y), f"{title}　{texts[p['material']]}", font=small, fill="#11696d"
            )
            fig.paste(crop, (x, y + 27))
    fig.save(OUT / "material_examples.jpg", quality=94, subsampling=0)


if __name__ == "__main__":
    create()

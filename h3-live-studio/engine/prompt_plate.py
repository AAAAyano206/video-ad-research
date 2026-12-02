"""Draw safe-area packaging without painting over the master's image rectangle."""

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def plate(order, fontfile, output):
    w, h = order["width"], order["height"]
    im = Image.new("RGBA", (w, h), "#102529")
    dr = ImageDraw.Draw(im)
    bboxes = []

    def text(x, y, line, size, ink):
        font = ImageFont.truetype(fontfile, size)
        dr.text((x, y), line, font=font, fill=ink, anchor="lt")
        bboxes.append(list(dr.textbbox((x, y), line, font=font, anchor="lt")))

    if order["format"] == "wide":
        viewport = [220, 36, 528, 352]
        text(26, 48, "汽车影像", 22, "#b5d6c9")
        dr.rectangle((26, 93, 70, 96), fill="#b5d6c9")
        text(24, 134, order["theme"], 35, "white")
        text(26, 200, "投放地区", 16, "#a7c3ba")
        text(26, 229, order["city"], 29, "#e5eee5")
        text(26, 357, order["cta"], 23, "white")
    else:
        viewport = [0, 228, 432, 288]
        text(31, 72, "汽车影像", 24, "#b5d6c9")
        text(29, 134, order["theme"], 47, "white")
        text(31, 557, "投放地区", 19, "#a7c3ba")
        text(31, 596, order["city"], 34, "white")
        dr.line((31, 661, 401, 661), fill="#648d85", width=2)
        text(31, 692, order["cta"], 25, "#e5eee5")
    x, y, vw, vh = viewport
    dr.rectangle((x, y, x + vw - 1, y + vh - 1), fill=(0, 0, 0, 0))
    im.save(output)
    return {
        "viewport": viewport,
        "title_boxes": bboxes,
        "rendered_city": order["city"],
        "rendered_cta": order["cta"],
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    fontfile = sys.argv[2]
    rows = json.load(sys.stdin)
    print(
        json.dumps(
            {o["id"]: plate(o, fontfile, root / (o["id"] + ".png")) for o in rows},
            ensure_ascii=False,
        )
    )

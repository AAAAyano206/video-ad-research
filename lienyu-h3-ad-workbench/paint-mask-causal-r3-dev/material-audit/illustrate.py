"""Show actual source sites behind material agreements and disagreements."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent / "results"
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"


def make_figure():
    data = json.loads((ROOT / "consensus.json").read_text())
    sites = sorted(data["points"], key=lambda item: item["id"])
    requested = [
        ("red_reflection_omitted", "body_paint", "旧反光区内，两人均判为漆面"),
        ("red_reflection_omitted", "physical_part", "旧反光区内，两人均判为非漆部件"),
        ("red_elsewhere_omitted", "body_paint", "旧反光区以外，两人均判为漏掉的漆面"),
        ("red_elsewhere_omitted", "uncertain", "旧反光区以外，两人均表示无法辨认"),
    ]
    fig = Image.new("RGB", (1152, 660), "white")
    draw = ImageDraw.Draw(fig)
    title = ImageFont.truetype(FONT, 34, index=1)
    regular = ImageFont.truetype(FONT, 24, index=1)
    draw.text(
        (28, 18), "同样是红色像素，十字中心落在哪种材料上？", font=title, fill="#172b36"
    )
    for i, (group, material, heading) in enumerate(requested):
        chosen = next(
            (
                p
                for p in sites
                if p["stratum"] == group and p["material_agreement"] == material
            ),
            None,
        )
        if chosen is None:
            raise ValueError(f"No observed source site for {group}/{material}")
        ix = int(chosen["id"][1:]) - 1
        page, cell = divmod(ix, 6)
        row, col = divmod(cell, 2)
        with Image.open(ROOT / "panels" / f"sheet-{page + 1:02d}.png") as original:
            cropped = original.crop(
                (col * 412, row * 194, (col + 1) * 412, (row + 1) * 194)
            ).resize((546, 257))
        x, y = 22 + i % 2 * 574, 70 + i // 2 * 292
        draw.text((x, y), heading, font=regular, fill="#04686B")
        fig.paste(cropped, (x, y + 28))
    fig.save(ROOT / "material_examples.jpg", quality=93, subsampling=0)


if __name__ == "__main__":
    make_figure()

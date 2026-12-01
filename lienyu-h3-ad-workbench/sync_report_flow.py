"""Rebuild the opening figure of the leadership report from its PROJECT_PROGRESS table."""

import argparse
from io import BytesIO
from pathlib import Path

from docx import Document
from PIL import Image, ImageDraw, ImageFont


HEADING = "## 首页研究步骤"
COLUMNS = ["研究步骤", "出发点", "实验与对照", "结论与适用范围", "报告页"]
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"


def read_rows(markdown):
    section = markdown.split(HEADING + "\n", 1)[1].split("\n## ", 1)[0]
    table = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in section.splitlines()
        if line.startswith("|")
    ]
    if table[0] != COLUMNS or len(table) < 3:
        raise ValueError("首页研究步骤缺少表头或数据")
    rows = table[2:]
    if any(len(row) != len(COLUMNS) or not all(row) for row in rows):
        raise ValueError("首页研究步骤缺少字段")
    return rows


def build_figure(rows):
    image = Image.new("RGB", (1720, 1510), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(FONT, 31, index=1)
    small = ImageFont.truetype(FONT, 24, index=1)
    step_font = ImageFont.truetype(FONT, 34, index=1)
    ink, teal, navy = "#183446", "#006C68", "#17394C"
    columns = ((66, 246), (325, 347), (684, 505), (1203, 510))
    draw.rounded_rectangle((1, 1, 1718, 76), radius=13, fill=navy)
    for label, (x, _) in zip(COLUMNS[:4], columns):
        draw.text((x, 39), label, font=step_font, anchor="lm", fill="white")

    def place(x, center, lines, face, max_width, color, spacing):
        for j, line in enumerate(lines):
            if draw.textlength(line, font=face) > max_width:
                raise ValueError(f"首页栏宽不足，请精简或换行：{line}")
            y = center + (j - (len(lines) - 1) / 2) * spacing
            draw.text((x, y), line, font=face, anchor="lm", fill=color)

    row_height = (1504 - 84) / len(rows)
    for index, (step, question, method, result, pages) in enumerate(rows):
        y = round(84 + index * row_height)
        bottom = round(84 + (index + 1) * row_height)
        center = (y + bottom) // 2
        draw.rectangle((0, y, 1719, bottom), fill="#F0F5F5" if index % 2 else "white")
        draw.line((0, bottom - 1, 1719, bottom - 1), fill="#D1DFDF", width=2)
        if index:
            draw.line((29, y, 29, center), fill="#8EAFAF", width=3)
        if index + 1 < len(rows):
            draw.line((29, center, 29, bottom - 2), fill="#8EAFAF", width=3)
            draw.polygon([(22, bottom - 11), (36, bottom - 11), (29, bottom - 2)], fill="#8EAFAF")
        draw.ellipse((7, center - 22, 51, center + 22), fill=teal)
        draw.text((29, center), str(index + 1), font=font, anchor="mm", fill="white")
        place(66, center - 20, [step], step_font, 244, ink, 0)
        page_label = f"第 {pages} 页"
        page_lines = [page_label]
        if draw.textlength(page_label, font=small) > 250:
            groups = pages.split("、")
            split = (len(groups) + 1) // 2
            page_lines = ["第 " + "、".join(groups[:split]) + "、", "、".join(groups[split:]) + " 页"]
        place(66, center + 31, page_lines, small, 250, "#425966", 27)
        for field, (x, width), color in zip((question, method, result), columns[1:], (ink, ink, teal)):
            lines = field.split("<br>")
            if len(lines) * 39 + 12 > row_height:
                raise ValueError(f"首页行高不足：{step}")
            place(x, center, lines, font, width, color, 39)
    return image


def sync_flow(document, markdown):
    rows = read_rows(markdown)
    shape = document.inline_shapes[0]._inline
    if shape.docPr.get("name") != "图 1":
        raise ValueError("首页图编号或位置已变动，需重新定位")
    image_part = document.part.related_parts[shape.graphic.graphicData.pic.blipFill.blip.embed]
    output = BytesIO()
    build_figure(rows).save(output, format="PNG")
    image_part._blob = output.getvalue()
    description = [
        f"{i}. {step}。{q} {method} {result} 详见第 {pages} 页。".replace("<br>", "")
        for i, (step, q, method, result, pages) in enumerate(rows, 1)
    ]
    shape.docPr.set("descr", "\n".join(description))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("progress", type=Path)
    parser.add_argument("input_docx", type=Path)
    parser.add_argument("output_docx", type=Path)
    args = parser.parse_args()
    if args.input_docx.resolve() == args.output_docx.resolve():
        parser.error("请另存暂存稿，完成渲染核对后再发布到原路径")
    doc = Document(args.input_docx)
    sync_flow(doc, args.progress.read_text(encoding="utf-8"))
    doc.save(args.output_docx)

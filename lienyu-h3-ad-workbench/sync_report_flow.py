"""Synchronize the report flow diagram and evidence index with PROJECT_PROGRESS."""

import argparse
import re
from io import BytesIO
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont

HEADING = "## 首页研究步骤"
COLUMNS = ["研究步骤", "出发点", "实验与对照", "结论与适用范围", "报告页"]
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"
EVIDENCE_INTRO = "按首页流程图的步骤编号查找。表中每一行都指向有关的基础说明和实测页。"


def read_rows(markdown):
    section = markdown.split(HEADING + "\n", 1)[1].split("\n## ", 1)[0]
    table = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in section.splitlines()
        if line.startswith("|")
    ]
    if len(table) < 3 or table[0] != COLUMNS:
        raise ValueError("首页研究步骤缺少表头或数据")
    rows = table[2:]
    if any(len(row) != len(COLUMNS) or not all(row) for row in rows):
        raise ValueError("首页研究步骤缺少字段")
    return rows


def build_figure(rows):
    """Draw the sequence as separate nodes linked by directional arrows."""
    width = 1720
    columns = 4
    card_width, card_height = 394, 235
    start_x, start_y = 14, 12
    x_pitch, y_pitch = 432, 265
    height = ((len(rows) - 1) // columns * y_pitch) + card_height + 2 * start_y
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    heading = ImageFont.truetype(FONT, 34, index=1)
    body = ImageFont.truetype(FONT, 25, index=1)
    index_font = ImageFont.truetype(FONT, 31, index=1)
    teal, ink, muted = "#006C68", "#163849", "#405A61"
    cards = [("#EDF5F4", "#8BB7AF"), ("#F0F5F8", "#9EB7C4"), ("#EAF4F0", "#8DB8A8")]

    def fit_lines(value, max_width):
        lines = []
        for paragraph in value.split("<br>"):
            line = ""
            for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9/,.%+\-]*|.", paragraph):
                parts = (token,) if draw.textlength(token, font=body) <= max_width else token
                for part in parts:
                    if line and draw.textlength(line + part, font=body) > max_width:
                        lines.append(line.rstrip())
                        line = ""
                    line += part if line else part.lstrip()
            if line:
                lines.append(line)
        return lines

    def position(index):
        row, col = divmod(index, columns)
        return start_x + (
            columns - 1 - col if row % 2 else col
        ) * x_pitch, start_y + row * y_pitch

    for index in range(len(rows) - 1):
        x, y = position(index)
        next_x, next_y = position(index + 1)
        if next_y != y:
            center = x + card_width // 2
            base, tip = (center, y + card_height + 6), (center, next_y - 7)
            wings = [(center - 12, tip[1] - 14), (center + 12, tip[1] - 14)]
        else:
            center = y + card_height // 2
            direction = 1 if next_x > x else -1
            base = (x + card_width + 9 if direction > 0 else x - 9, center)
            tip = (next_x - 9 if direction > 0 else next_x + card_width + 9, center)
            wings = [(tip[0] - direction * 21, center + dy) for dy in (-13, 13)]
        draw.line((base, tip), fill=teal, width=7)
        draw.polygon([tip, *wings], fill=teal)

    for index, (step, question, trial, conclusion, _) in enumerate(rows):
        x, y = position(index)
        fill, border = cards[(index // 3) % len(cards)]
        draw.rounded_rectangle(
            (x, y, x + card_width, y + card_height),
            radius=22,
            fill=fill,
            outline=border,
            width=3,
        )
        draw.ellipse((x + 18, y + 15, x + 65, y + 62), fill=teal)
        draw.text(
            (x + 42, y + 39), str(index + 1), font=index_font, fill="white", anchor="mm"
        )
        draw.text((x + 76, y + 43), step, font=heading, fill=ink, anchor="lm")
        for lane, (label, value) in enumerate((("问", question), ("试", trial), ("得", conclusion))):
            top = y + 73 + lane * 51
            draw.text((x + 16, top), label, font=body, fill=teal, anchor="lt")
            lines = fit_lines(value, card_width - 75)
            if len(lines) > 2:
                raise ValueError(f"请将首页流程图中的单项文字缩短至两行：{step} {value}")
            for offset, line in enumerate(lines):
                draw.text((x + 55, top + offset * 25), line, font=body, fill=muted, anchor="lt")
    return image


def evidence_intro(document):
    index = next((p for p in document.paragraphs if p.text == EVIDENCE_INTRO), None)
    if index is not None:
        return index
    first_topic = next(
        p for p in document.paragraphs if p.paragraph_format.page_break_before
    )
    tag = first_topic.insert_paragraph_before("研究总览　实测索引", style="Section Tag")
    tag.paragraph_format.page_break_before = True
    first_topic.insert_paragraph_before("分步实验与证据", style="Heading 1")
    return first_topic.insert_paragraph_before(EVIDENCE_INTRO, style="Intro")


def add_evidence_table(document, intro, rows):
    """Replace the native Word table that follows the flow diagram."""
    page_anchors = {}
    for paragraph in document.paragraphs:
        if paragraph.style.style_id != "TOC1":
            continue
        for link in paragraph.hyperlinks:
            _, separator, page = link.text.rpartition("\t")
            if separator and page.isdecimal() and link.fragment:
                page_anchors[page] = link.fragment

    table_name = "首页研究步骤与证据"
    previous = intro._p.getnext()
    if previous is not None and previous.tag == qn("w:tbl"):
        label = previous.find(f"{qn('w:tblPr')}/{qn('w:tblCaption')}")
        if label is not None and label.get(qn("w:val")) == table_name:
            previous.getparent().remove(previous)

    table = document.add_table(rows=1, cols=len(COLUMNS))
    intro._p.addnext(table._tbl)
    table.autofit = False
    table.style = "Normal Table"
    widths = [1.20, 1.32, 1.67, 2.12, 0.59]
    for col, width in zip(table.columns, widths, strict=True):
        col.width = Inches(width)
    props = table._tbl.tblPr
    margins = OxmlElement("w:tblCellMar")
    for side, value in (
        ("top", "5"),
        ("bottom", "5"),
        ("left", "68"),
        ("right", "68"),
    ):
        margin = OxmlElement(f"w:{side}")
        margin.set(qn("w:w"), value)
        margin.set(qn("w:type"), "dxa")
        margins.append(margin)
    props.append(margins)
    label = OxmlElement("w:tblCaption")
    label.set(qn("w:val"), table_name)
    props.append(label)
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))

    headers = ("步骤", *COLUMNS[1:])
    for index, fields in enumerate([headers, *rows]):
        row = table.rows[0] if index == 0 else table.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for col, (cell, value, width) in enumerate(
            zip(row.cells, fields, widths, strict=True)
        ):
            cell.width = Inches(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            shade = OxmlElement("w:shd")
            shade.set(
                qn("w:fill"),
                "17394C" if index == 0 else ("EEF4F4" if index % 2 else "F8FAFA"),
            )
            cell._tc.get_or_add_tcPr().append(shade)
            p = cell.paragraphs[0]
            f = p.paragraph_format
            f.space_before = Pt(0)
            f.space_after = Pt(0)
            f.line_spacing = Pt(8.9)
            f.keep_with_next = False
            if index and col == 0:
                value = f"{index} {value}"
            run = p.add_run(value.replace("<br>", ""))
            run.font.size = Pt(8.7)
            run.bold = index == 0 or col == 0
            run.font.color.rgb = RGBColor.from_string(
                "FFFFFF" if index == 0 else "17394C"
            )
            if index and col == len(COLUMNS) - 1 and value in page_anchors:
                link = OxmlElement("w:hyperlink")
                link.set(qn("w:anchor"), page_anchors[value])
                run.underline = True
                run.font.color.rgb = RGBColor.from_string("126A66")
                p._p.append(link)
                link.append(run._r)


def sync_flow(document, markdown):
    rows = read_rows(markdown)
    section = markdown.split(HEADING + "\n", 1)[1].split("\n## ", 1)[0]
    evidence_page = re.search(r"第\s*(\d+)\s*页证据索引", section)
    evidence_page = evidence_page[1] if evidence_page else "2"
    inline = document.inline_shapes[0]
    shape = inline._inline
    if shape.docPr.get("name") != "图 1":
        raise ValueError("首页图编号或位置已变动，需重新定位")
    image_part = document.part.related_parts[
        shape.graphic.graphicData.pic.blipFill.blip.embed
    ]
    output = BytesIO()
    graph = build_figure(rows)
    graph.save(output, format="PNG")
    image_part._blob = output.getvalue()
    inline.height = round(inline.width * graph.height / graph.width)
    steps = "，接着".join(row[0] for row in rows)
    shape.docPr.set(
        "descr",
        f"沿箭头依次阅读 {len(rows)} 步研究流程。{steps}。第 {evidence_page} 页列出各步骤的实验、结论及证据页码。",
    )
    caption = next(p for p in document.paragraphs if p.text.startswith("图 1　"))
    caption.runs[
        0
    ].text = (
        "图 1　沿箭头阅读。每个节点依次给出要回答的问题、做过的试验和取得的结果。"
        f"第 {evidence_page} 页列出对应章节页码。"
    )
    add_evidence_table(document, evidence_intro(document), rows)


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

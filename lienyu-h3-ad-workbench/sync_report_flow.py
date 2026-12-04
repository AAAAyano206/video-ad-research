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
from report_diagram import draw_overview

HEADING = "## 首页研究步骤"
COLUMNS = ["研究步骤", "出发点", "实验与对照", "结论与适用范围", "报告页"]
FONT_DIR = Path(__file__).resolve().parents[1] / "research" / "report-fonts"
EVIDENCE_INTRO = "按首页流程图的步骤编号查找。表中每一行都指向有关的基础说明和实测页。"
UNIFIED_CAPTION = "研究流程。沿四个阶段阅读，框内的「问」「验」「得」分别说明研究问题、试验和结果。"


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
    names = [row[0] for row in rows]
    if names[0] == "母版与三层路线":
        labels = ("确定路径与材料", "验证零件与人物", "验证场景与光学", "组合、成本与验收")
        boundaries = ("轮毂与滚动", "环境与视差", "同单组合")
    else:
        labels = ("确定母版与路径", "验证局部与远景", "验证光影与形体", "验证组合与交付")
        boundaries = ("车漆与材料", "天气与光照", "同单组合")
    first = [0, *(names.index(label) for label in boundaries)]
    sizes = [end - start for start, end in zip(first, first[1:] + [len(rows)])]
    stages = list(zip(labels, sizes, strict=True))
    return draw_overview(rows, stages, FONT_DIR)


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
    shape.xpath(".//pic:spPr/a:xfrm/a:ext")[0].set("cy", str(inline.height))
    steps = "，接着".join(row[0] for row in rows)
    shape.docPr.set(
        "descr",
        f"沿横向主线读研究阶段，顺分支查看 {len(rows)} 项研究。{steps}。第 {evidence_page} 页列出各步骤的实验、结论及证据页码。",
    )
    unified = next((p for p in document.paragraphs if UNIFIED_CAPTION in p.text), None)
    if unified is not None:
        unified.runs[0].text = f"图 01　{UNIFIED_CAPTION}第 {evidence_page} 页可直达对应章节。"
        shape.docPr.set("descr", f"{UNIFIED_CAPTION}{steps}。第 {evidence_page} 页可直达对应章节。")
        return
    caption = next(p for p in document.paragraphs if p.text.startswith("图 1　"))
    caption.runs[
        0
    ].text = (
        "图 1　沿横向主线读阶段，顺分支看实验。每个方框依次列出问题、试验和结果。"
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

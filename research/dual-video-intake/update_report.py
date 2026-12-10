"""Append the measured dual-entry result while retaining the existing report pagination."""
from copy import deepcopy
import json
from pathlib import Path
import sys

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Inches, RGBColor
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / ".runtime/dual-intake"
sys.path.insert(0, str(ROOT / "lienyu-h3-ad-workbench"))
from sync_report_flow import sync_flow

TITLE = "自产视频与外部 MP4 的双入口实测"
BOOKMARK = "dual_video_intake"
ARTIFACT_ROOT = "https://github.com/AAAAyano206/video-ad-research/blob/main/"


def link(paragraph, label, target, internal=True):
    ref = OxmlElement("w:hyperlink")
    if internal:
        ref.set(qn("w:anchor"), target)
    else:
        ref.set(qn("r:id"), paragraph.part.relate_to(target, RT.HYPERLINK, is_external=True))
    run = paragraph.add_run(label)
    run.underline = True
    run.font.color.rgb = RGBColor.from_string("126A66")
    paragraph._p.append(ref)
    ref.append(run._r)


def bookmark(document, paragraph, name):
    max_id = max(int(e.get(qn("w:id"))) for e in document._element.xpath(".//w:bookmarkStart"))
    start, end = OxmlElement("w:bookmarkStart"), OxmlElement("w:bookmarkEnd")
    start.set(qn("w:name"), name)
    for node in (start, end):
        node.set(qn("w:id"), str(max_id + 1))
    paragraph._p.get_or_add_pPr().addnext(start)
    paragraph._p.append(end)


def figure():
    with Image.open(WORK / "same-frame.jpg") as source:
        # Board row 2 and row 6 are the same 3.0 s inspection point for both sources.
        row_height = 230
        rows = (1, 5)
        result = Image.new("RGB", (source.width, len(rows) * row_height))
        for i, row in enumerate(rows):
            strip = source.crop((0, row * row_height, source.width, (row + 1) * row_height))
            result.paste(strip, (0, i * row_height))
        target = WORK / "word-comparison.jpg"
        result.save(target, quality=94)
    return target


def rgb_after_mask(row):
    return row["wall_s"]["rgb_grade_s"] + row["delivery"]["rgb"]["wall_with_interchange_hypit_audio_and_checks_s"]


def write_document():
    source = ROOT / "automotive-ad-research-and-validation.docx"
    doc = Document(source)
    progress = (ROOT / "PROJECT_PROGRESS.md").read_text()
    sync_flow(doc, progress)
    if any(b.get(qn("w:name")) == BOOKMARK for b in doc._element.xpath(".//w:bookmarkStart")):
        raise ValueError("The report already contains the double-entry experiment.")
    doc.paragraphs[0].runs[0].text = "项目研究手册　｜　2026 年 12 月 10 日修订"
    for row in doc.tables[0].rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.text = run.text.replace("实验记录截至 2026 年 12 月 4 日。", "实验记录截至 2026 年 12 月 10 日。")
    previous = [p for p in doc.paragraphs if p.style.name == "Unified Toc"][-1]
    next_p = next(p for p in doc.paragraphs if p._p is previous._p.getnext())
    entry = next_p.insert_paragraph_before(style=previous.style)
    this_props = entry._p.get_or_add_pPr()
    entry._p.replace(this_props, deepcopy(previous._p.pPr))
    entry.add_run("14　")
    link(entry, TITLE, BOOKMARK)
    entry.add_run("\t95")

    a, b = [json.loads((WORK / case / "result.json").read_text()) for case in ("generated", "external")]
    kicker = doc.add_paragraph("第 14 章　　", style="Unified Kicker")
    kicker.paragraph_format.page_break_before = True
    kicker.paragraph_format.keep_with_next = True
    link(kicker, "目录", "toc")
    heading = doc.add_paragraph(TITLE, style="Heading 1")
    bookmark(doc, heading, BOOKMARK)
    doc.add_paragraph(
        "两种输入均用同一色卡做六秒换漆，输出 144 帧。自产 H3 母版凭生成回执绑定原片并读取已审核蒙版。"
        "外部实拍只交 MP4，从片中标出 8 个关键帧的机盖内区，插值后保护玻璃、灯和前杠。两类都用原画亮度生成颜色引导。",
        style="Unified Lead")
    plate = doc.add_paragraph(style="Unified Figure")
    picture = plate.add_run().add_picture(str(figure()), width=Inches(6.44))
    picture._inline.docPr.set("descr", "自产与外部实拍的输入、漆面蒙版、RGB 出片与秩三潜空间出片。")
    doc.add_paragraph("图 170　同一时刻 3.00 秒。绿色是允许写入的漆面。外部实拍只编辑机盖内区。", style="Unified Caption")

    for label, passage in (
        ("蒙版", "整车前景检测在外部 37/37 抽样帧有响应。即使选对实例，和已审漆面交并比中位数为 19.6%。"
         "单帧起始的光流末帧交并比为 42.7%。本次用复核关键帧外推蒙版。"),
        ("时间", f"蒙版到 RGB 成片分别 {rgb_after_mask(a):.2f}、{rgb_after_mask(b):.2f} 秒。"
         f"原 H3 VAE 两编码两解码累计 {a['vae_cold_compute_wall_s']:.1f}、{b['vae_cold_compute_wall_s']:.1f} 秒，"
         "来自 ModelArts 隔离 CPU。Hypit 都保住 144 帧与规范化原声音轨。"),
        ("验收", f"自产 RGB／潜空间通过 {a['quality']['rgb']['passes']}/{a['quality']['rgb']['checks_total']}、"
         f"{a['quality']['latent']['passes']}/{a['quality']['latent']['checks_total']} 项，"
         f"外部 RGB／潜空间通过 {b['quality']['rgb']['passes']}/{b['quality']['rgb']['checks_total']}、"
         f"{b['quality']['latent']['passes']}/{b['quality']['latent']['checks_total']} 项。"
         f"外部机盖潜空间版的亮度纹理相关为 {b['quality']['latent']['stats']['luma_highpass_correlation_p50']:.3f}，"
         "低于 0.84 的门槛。全车材质和跨片稳定性另行验收。"),
        ("依赖", "RGB 需要已审核的漆面蒙版、OpenCV、FFmpeg 和 Hypit。潜空间分支另需授权的原 H3 VAE 和隔离运行环境。"
         "变体新增文字 Token 与 H3 主模型调用均为 0。当前没有 NVIDIA 生产机的时延和显存实测。"),
    ):
        line = doc.add_paragraph()
        line.add_run(label + "　").bold = True
        line.add_run(passage)
    sources = doc.add_paragraph(style="Unified Link")
    link(sources, "实验设计、实测回执和同秒图", ARTIFACT_ROOT + "research/dual-video-intake/README.md", False)
    sources.add_run("　")
    link(sources, "外部实拍来源", "https://www.pexels.com/video/sports-car-on-the-road-7727415/", False)
    target = WORK / source.name
    doc.save(target)
    print(target)


if __name__ == "__main__":
    write_document()

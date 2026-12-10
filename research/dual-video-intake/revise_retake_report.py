"""Refresh the existing dual-intake page with the two complete viewing comparisons."""
import json

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Inches
from PIL import Image

from update_report import ARTIFACT_ROOT, BOOKMARK, ROOT, link, sync_flow

WORK = ROOT / ".runtime/dual-intake-retake"
MEDIA = ARTIFACT_ROOT + "research/dual-video-intake/media/"


def comparison():
    name = WORK / "report-same-frame.jpg"
    rows = (("generated", 1), ("external", 1))
    strips = Image.new("RGB", (1152, 410))
    for k, (scene, row) in enumerate(rows):
        with Image.open(WORK / f"{scene}-detail.jpg") as board:
            strips.paste(board.crop((0, row * 205, board.width, (row + 1) * 205)), (0, k * 205))
    strips.save(name, quality=94)
    return name


def revise():
    original = ROOT / "automotive-ad-research-and-validation.docx"
    document = Document(original)
    sync_flow(document, (ROOT / "PROJECT_PROGRESS.md").read_text())
    existing = list(document.paragraphs)
    start = next(i for i, paragraph in enumerate(existing)
                 if any(mark.get(qn("w:name")) == BOOKMARK for mark in paragraph._p.xpath("./w:bookmarkStart")))
    tail = existing[start + 1:]
    lead, old_figure, caption, mask, timing, results, dependencies, sources = tail
    lead.runs[0].text = (
        "同一画面里的浅铜首版只覆盖有限漆面，留有明显底色。"
        "自产样片回用同一 H3 母版上已归档的宝石红 001。外部实拍在同一原片上扩大机盖和灯间漆面蒙版，再出完整六秒红色候选。"
    )
    embed = old_figure._p.xpath(".//a:blip")[0].get(qn("r:embed"))
    document.part.related_parts[embed]._blob = comparison().read_bytes()
    pic = next(shape for shape in document.inline_shapes if shape._inline.graphic.graphicData.pic.blipFill.blip.embed == embed)
    pic.height = round(pic.width * 410 / 1152)
    pic._inline.xpath(".//pic:spPr/a:xfrm/a:ext")[0].set("cy", str(pic.height))
    pic._inline.docPr.set("descr", "各自第 3 秒原片、首版和当前选片的同秒局部。上行自产，下行外部实拍。")
    caption.runs[0].text = "图 170　同秒 3.00 秒。上为自产轮廓和深红漆，下为外部机盖与两侧灯间区域。"

    data = json.loads((WORK / "retake-results.json").read_text())
    a = data["generated"]["analysis"]
    b = data["external"]["analysis"]
    current = b["retake"]
    hours = sum(item["seconds"] for item in data["external"]["new_vae_jobs"].values())
    mask.runs[0].text = "范围　"
    mask.runs[1].text = "外部重新标记 12 个关键帧，补足灯间和翼子板可见漆面。玻璃、车灯和徽记留在保护区。暗色进气口延续原片。"
    timing.runs[0].text = "外部流程　"
    timing.runs[1].text = (
        f"复用原片 VAE 编码和中性解码，新增参考编码和编辑解码累计 {hours:.1f} 秒。"
        "原 H3 潜变量和隔离秩三提供色差，原片与参考保留亮暗纹理，再由 Hypit 核对时钟、出片和原声。"
    )
    results.runs[0].text = "同区域回读　"
    results.runs[1].text = (
        f"红色分量改变量中位数，自产从 {a['before']['red_shift_rgb_codes_p50']:.1f} 到 {a['ruby001']['red_shift_rgb_codes_p50']:.1f}，"
        f"外部从 {b['before']['red_shift_rgb_codes_p50']:.1f} 到 {current['red_shift_rgb_codes_p50']:.1f}。"
        f"外部当前版本亮暗细纹相关为 {current['luma_texture_r_p50']:.3f}。两条均保留 144 帧和对齐原声。"
    )
    dependencies.runs[0].text = "边界　"
    dependencies.runs[1].text = "外部仅验证了这条前视实拍的现有可见漆面。本轮换了目标色并扩大蒙版，展示差异来自整套修订。新增文字 Token 和 H3 主模型调用均为 0。"
    for element in list(sources._p):
        if element.tag != qn("w:pPr"):
            sources._p.remove(element)
    link(sources, "完整视频与同秒图", ARTIFACT_ROOT + "research/dual-video-intake/README.md", False)
    sources.add_run("　")
    link(sources, "自产宝石红 001", ARTIFACT_ROOT + "automotive-ad-offline-demo/media/paint/variant-001.mp4", False)
    sources.add_run("　")
    link(sources, "外部实拍换漆", MEDIA + "external-retake-latent.mp4", False)
    target = WORK / original.name
    document.save(target)
    print(target)


if __name__ == "__main__":
    revise()

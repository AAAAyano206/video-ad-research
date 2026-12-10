"""Update the external-shot media and measured reflection evidence on page 95."""
import json

from docx import Document
from docx.oxml.ns import qn
from PIL import Image

from update_report import ARTIFACT_ROOT, BOOKMARK, ROOT, link, sync_flow

WORK = ROOT / ".runtime/dual-intake-panels"
MEDIA = ARTIFACT_ROOT + "research/dual-video-intake/media/"


def proof_image():
    path = WORK / "front-panel-document.jpg"
    with Image.open(WORK / "external-panel-detail.jpg") as source:
        w = source.width
        page = Image.new("RGB", (w, 3 * 228), "#102531")
        for row, index in enumerate((1, 3, 5)):
            page.paste(source.crop((0, index * 228, w, (index + 1) * 228)), (0, row * 228))
        page.save(path, quality=93)
    return path


def render_update():
    source = ROOT / "automotive-ad-research-and-validation.docx"
    doc = Document(source)
    sync_flow(doc, (ROOT / "PROJECT_PROGRESS.md").read_text())
    contents = list(doc.paragraphs)
    section = next(i for i, para in enumerate(contents)
                   if any(entry.get(qn("w:name")) == BOOKMARK for entry in para._p.xpath("./w:bookmarkStart")))
    lead, figure, caption, scope, procedure, conclusion, limitation, links = contents[section + 1:]
    data = json.loads((WORK / "front-panels-results.json").read_text())
    proof = data["proof"]
    if not all(data["checks"].values()):
        raise ValueError("Report requires a passing full-length external export.")
    guards = data["protected_rgb_mae_p95"]
    lighting = data["lighting"]
    lead.runs[0].text = (
        "自产母版仍以已归档的宝石红 001 展示。"
        "外部实拍上一版的红色集中在机盖，本轮沿原片接缝把机盖、两侧可见翼子板和前杠两侧喷漆件连起来。"
    )
    embed = figure._p.xpath(".//a:blip")[0].get(qn("r:embed"))
    asset = proof_image()
    doc.part.related_parts[embed]._blob = asset.read_bytes()
    picture = next(item for item in doc.inline_shapes
                   if item._inline.graphic.graphicData.pic.blipFill.blip.embed == embed)
    with Image.open(asset) as image:
        picture.height = round(picture.width * image.height / image.width)
    picture._inline.xpath(".//pic:spPr/a:xfrm/a:ext")[0].set("cy", str(picture.height))
    picture._inline.docPr.set("descr", "外部片在日照、1 次进阴影和深阴影的原片、修前及分件修后局部。")
    caption.runs[0].text = "图 170　外部片 3.00、4.83、5.88 秒同帧放大。三栏依次为原片、修前和修后。"

    scope.runs[0].text = "范围　"
    scope.runs[1].text = "沿 21 个关键帧细化前围边界，分别保护灯罩轮廓、徽记、进气口和下唇。采用原始实拍的 768×512 画面完成复合。"
    procedure.runs[0].text = "过程　"
    seconds = sum(row["seconds"] for row in proof["new_vae_jobs"].values())
    procedure.runs[1].text = (
        f"复用原片 VAE 编解码，新增原 H3 参考编码与编辑解码，合计 {seconds:.1f} 秒。"
        "隔离秩三校正局部色差，原片保留亮暗结构，Hypit 输出完整六秒并核验原声。"
    )
    conclusion.runs[0].text = "全段回读　"
    count = min(panel["colored_frames"] for panel in data["panels"].values())
    conclusion.runs[1].text = (
        f"机盖、左右翼子板、左右前杠漆面分别至少 {count}/144 帧达到颜色标线。"
        f"灯壳与车标保护区像素均差 P95 为 {guards['lamps']:.2f} 和 {guards['badges']:.2f}（0–255）。"
        f"漆面帧间亮度趋势相关为 {lighting['luma_trend_r']:.3f}。"
    )
    limitation.runs[0].text = "样本边界　"
    limitation.runs[1].text = "覆盖单条前视镜头，由日照进入深阴影，片尾停留于阴影。取样回读和帧时钟均以完整 144 帧计。"
    for node in list(links._p):
        if node.tag != qn("w:pPr"):
            links._p.remove(node)
    for i, (name, url) in enumerate((
        ("修前完整视频", MEDIA + "external-retake-latent.mp4"),
        ("修后完整视频", MEDIA + "external-front-panels-latent.mp4"),
        ("同秒图、亮度记录与回执", ARTIFACT_ROOT + "research/dual-video-intake/README.md"),
    )):
        if i:
            links.add_run("　")
        link(links, name, url, False)
    result = WORK / source.name
    doc.save(result)
    print(result)


if __name__ == "__main__":
    render_update()

"""Update the external-shot media and measured reflection evidence on page 95."""
import argparse
from copy import deepcopy
import json

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches
from PIL import Image

from update_report import ARTIFACT_ROOT, BOOKMARK, ROOT, bookmark, link, sync_flow

WORK = ROOT / ".runtime/dual-intake-panels"
SHADOW = ROOT / ".runtime/dual-intake-shadow"
MATERIAL = ROOT / ".runtime/dual-intake-material-v2"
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


def editable_section():
    source = ROOT / "automotive-ad-research-and-validation.docx"
    doc = Document(source)
    sync_flow(doc, (ROOT / "PROJECT_PROGRESS.md").read_text())
    contents = list(doc.paragraphs)
    section = next(i for i, para in enumerate(contents)
                   if any(entry.get(qn("w:name")) == BOOKMARK for entry in para._p.xpath("./w:bookmarkStart")))
    return source, doc, contents[section + 1:section + 9]


def revise_figure(doc, figure, asset, description):
    embed = figure._p.xpath(".//a:blip")[0].get(qn("r:embed"))
    doc.part.related_parts[embed]._blob = asset.read_bytes()
    picture = next(item for item in doc.inline_shapes
                   if item._inline.graphic.graphicData.pic.blipFill.blip.embed == embed)
    with Image.open(asset) as image:
        picture.height = round(picture.width * image.height / image.width)
    picture._inline.xpath(".//pic:spPr/a:xfrm/a:ext")[0].set("cy", str(picture.height))
    picture._inline.docPr.set("descr", description)


def revise_links(paragraph, entries):
    for node in list(paragraph._p):
        if node.tag != qn("w:pPr"):
            paragraph._p.remove(node)
    for i, (name, url) in enumerate(entries):
        if i:
            paragraph.add_run("　")
        link(paragraph, name, url, False)


def render_update():
    source, doc, contents = editable_section()
    lead, figure, caption, scope, procedure, conclusion, limitation, links = contents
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
    revise_figure(doc, figure, proof_image(), "外部片在日照、1 次进阴影和深阴影的原片、修前及分件修后局部。")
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
    revise_links(links, (
        ("修前完整视频", MEDIA + "external-retake-latent.mp4"),
        ("修后完整视频", MEDIA + "external-front-panels-latent.mp4"),
        ("同秒图、亮度记录与回执", ARTIFACT_ROOT + "research/dual-video-intake/README.md"),
    ))
    result = WORK / source.name
    doc.save(result)
    print(result)


def render_shadow_update():
    source, doc, contents = editable_section()
    lead, figure, caption, cause, procedure, conclusion, limitation, links = contents
    result = json.loads((SHADOW / "shadow-uniform-results.json").read_text())
    if not all(result["checks"].values()):
        raise ValueError("Shadow report requires a passing full-shot export.")
    tail = result["last_frame"]
    optical = result["protected_rgb_mae_p95"]
    lead.runs[0].text = (
        "外部实拍样片退回视觉复核。前围仍有贴片感，边界和反光过渡不足。"
        "本页保留暗部色强复算作为失败对照。自产母版仍用宝石红 001。"
    )
    revise_figure(doc, figure, SHADOW / "external-shadow-last-frame.jpg",
                  "最后一帧的原片、上一版、统一校准版。下排放大画面左侧灯和前杠。")
    caption.runs[0].text = "图 170　最后一帧 5.958 秒的失败对照。下排放大左侧车灯及前杠漆件。"
    cause.runs[0].text = "原因　"
    cause.runs[1].text = (
        f"尾帧左前杠漆面仍覆盖 {tail['paint_samples']} 个核心像素，源亮度中位 {tail['source_luma_p50']:.2f}/255。"
        f"旧版红色增量在封装前为 {tail['before_pre_hypit_red_p50']:.1f}，成片回读为 {tail['before_red_p50']:.1f}，低于 15 的标线。"
    )
    procedure.runs[0].text = "统一规则　"
    procedure.runs[1].text = (
        "根据原片亮度增加暗部底漆色度，随亮度抬升平滑退出，高光处压低补偿。"
        "新材质参考经原 H3 VAE 编码、隔离秩三和重新解码，复合保留原亮暗结构，再由 Hypit 出片。"
    )
    conclusion.runs[0].text = "全段回读　"
    conclusion.runs[1].text = (
        f"左前杠与其他四个漆面区域均 144/144，尾帧红色增量 {tail['after_red_p50']:.1f}。"
        f"灯罩和车标保护区均差 P95 为 {optical['lamps']:.2f}、{optical['badges']:.2f} 个 8 位码值。"
        f"入影细纹相关为 {result['lighting']['shadow_luma_texture_r_p50']:.3f}。"
    )
    limitation.runs[0].text = "判定　"
    limitation.runs[1].text = (
        "144/144 仅覆盖色强条件。展示判断检查全段的漆区边界、灯罩周边和光泽连续性，当前画质退回修正。"
    )
    revise_links(links, (
        ("上一轮失败对照", MEDIA + "external-front-panels-latent.mp4"),
        ("暗部校准失败对照", MEDIA + "external-front-panels-shadow-uniform.mp4"),
        ("同秒图和逐帧回执", ARTIFACT_ROOT + "research/dual-video-intake/README.md"),
    ))
    path = SHADOW / source.name
    doc.save(path)
    print(path)


def render_material_update():
    source, doc, contents = editable_section()
    lead, figure, caption, scope, process, measurements, limitation, links = contents
    record = json.loads((MATERIAL / "material-boundary-results.json").read_text())
    review = record["visual_review"]
    if not isinstance(review, dict) or review.get("status") != "accepted" or not all(record["technical_checks"].values()):
        raise ValueError("The reviewed material retake must pass before publishing the report.")
    proof = MATERIAL / "material-report.jpg"
    with Image.open(MATERIAL / "external-material-detail.jpg") as board:
        board.crop((0,0,board.width,3*224)).save(proof,quality=95)
    revise_figure(doc, figure, proof, "外部实拍原片、失败版及材质重做版的玻璃下沿、灯壳和入影同秒对照。")
    guard = record["optical_boundary_readback"]
    lead.runs[0].text = (
        "自产继续使用宝石红 001。外部片重做挡风玻璃下沿、灯壳轮廓以及机盖、翼子板和前杠之间的光泽过渡。"
        "全段按日照、入影和深阴影检查。"
    )
    caption.runs[0].text = "图 170　3.00、4.42、4.83 秒同秒放大。三列为实拍原片、上一版和材质重做版。"
    scope.runs[0].text = "边界　"
    scope.runs[1].text = (
        "从实拍追挡风玻璃底部黑边，左右灯壳分别贴合实际轮廓，保留车标、雨刷、透明灯罩和黑色格栅。"
    )
    process.runs[0].text = "材质　"
    process.runs[1].text = (
        "原 H3 参考中的四张正面画面用于估计各块面红漆和反光的低频分布。保留实拍反光的亮暗与运动，"
        "原 VAE、隔离秩三与 Hypit 完成换色出片。"
    )
    measurements.runs[0].text = "全段回读　"
    measurements.runs[1].text = (
        f"玻璃下沿保护区均差 P95 从 {guard['cowl']['before_rgb_mae_p95']:.2f} 降到 "
        f"{guard['cowl']['after_rgb_mae_p95']:.2f}，灯壳从 {guard['lenses']['before_rgb_mae_p95']:.2f} 降到 "
        f"{guard['lenses']['after_rgb_mae_p95']:.2f}（8 位码值）。完整 144 帧和原声保留。"
    )
    limitation.runs[0].text = "范围　"
    limitation.runs[1].text = "画质判定覆盖这一条外部前视镜头。原 H3 参考提供材质样本，成片的机位、车身轮廓和光照时序来自实拍。"
    revise_links(links, (
        ("修前完整视频", MEDIA + "external-front-panels-shadow-uniform.mp4"),
        ("修后完整视频", MEDIA + "external-front-material-latent.mp4"),
        ("完整同秒图和实测回执", ARTIFACT_ROOT + "research/dual-video-intake/README.md"),
    ))
    path = MATERIAL / source.name
    doc.save(path)
    print(path)


def render_panel_light_update():
    work = ROOT / ".runtime/dual-intake-panel-light"
    result = json.loads((work / "panel-light-results.json").read_text())
    review = result["visual_review"]
    if not isinstance(review, dict) or review.get("status") != "accepted" or not all(result["technical_checks"].values()):
        raise ValueError("A visual decision is required before reporting this cut as selected")
    source, document, paragraphs = editable_section()
    lead, figure, caption, scope, process, measurements, limitation, links = paragraphs
    proof = work / "word-proof.jpg"
    with Image.open(work / "external-panel-light-detail.jpg") as board:
        rows = (1, 3, 6)
        height = board.height // 7
        printable = Image.new("RGB", (board.width, height*len(rows)), "#102531")
        for i, row in enumerate(rows):
            printable.paste(board.crop((0,row*height,board.width,(row+1)*height)), (0,i*height))
        printable.save(proof,quality=95)
    revise_figure(document,figure,proof,"实拍原片、修前和分件参照修后的日照、入影边界和深阴影。")
    lead.runs[0].text = "自产沿用宝石红 001。外部六秒实拍把可见翼子板、前杠漆件与机盖按部件换成酒红，检查由日照入影时同一层漆的反光连续性。"
    caption.runs[0].text = "图 170　3.00、4.71、5.96 秒。每行依次为实拍原片、修前及修后。"
    scope.runs[0].text = "分件　"
    scope.runs[1].text = "补入旧蒙版遗漏的肩线和前围外侧，沿灯壳、挡风玻璃黑边、车标和黑色进气口设保护区。"
    process.runs[0].text = "材质　"
    process.runs[1].text = "复用一条 H3 参考片，在日照、入影和深阴影各取三帧。各漆件分别估计色调，由本片光照驱动。逐帧引导经原 VAE 和隔离秩三写入，Hypit 导出。"
    measurements.runs[0].text = "全段回读　"
    fixed = result["fixed_previous_regions"]
    measurements.runs[1].text = (
        "在上一版固定复核区，左右前杠色强过线帧数分别从 123、85 升到 "
        f"{fixed['left_bumper']['colored_frames']}、{fixed['right_bumper']['colored_frames']}。"
        f"光学件逐帧均差 P95 最大 {max(row['after_rgb_mae_p95'] for row in result['optical_readback'].values()):.2f}/255。144 帧及原声音轨对齐。"
    )
    limitation.runs[0].text = "适用范围　"
    limitation.runs[1].text = "参考按部件和光照取样，实拍提供反光的位置和时序。验证限于这条前视镜头，无同车实拍红漆真值。"
    revise_links(links, (
        ("修前完整视频",MEDIA+"external-front-material-latent.mp4"),
        ("修后完整视频",MEDIA+"external-panel-light-latent.mp4"),
        ("同秒图和实测回执",ARTIFACT_ROOT+"research/dual-video-intake/README.md"),
    ))
    output = work/source.name
    document.save(output)
    print(output)


def render_side_transfer_update():
    work=ROOT / ".runtime/external-paint-transfer"
    data=json.loads((work/"side-transfer-results.json").read_text())
    review = data["visual_review"]
    if not isinstance(review,dict) or review.get("status")!="accepted" or not all(data["checks"].values()):
        raise ValueError("The transfer experiment requires technical and visual acceptance")
    source, doc, existing=editable_section()
    if any(mark.get(qn("w:name"))=="external_side_transfer" for mark in doc._element.xpath(".//w:bookmarkStart")):
        raise ValueError("The side transfer page is already present")
    existing[-1].add_run("　")
    link(existing[-1],"侧前迁移 · 第 96 页","external_side_transfer")

    kicker=doc.add_paragraph("第 14 章　跨机位复验　",style="Unified Kicker")
    kicker.paragraph_format.page_break_before=True
    kicker.paragraph_format.keep_with_next=True
    link(kicker,"目录","toc")
    heading=doc.add_paragraph("外部侧前跟拍的换漆迁移与窗框",style="Heading 2")
    bookmark(doc,heading,"external_side_transfer")
    doc.add_paragraph("本例换用独立实拍。六秒侧前跟拍可见门板、近侧 A 柱与车顶窗沿，画面从日照进入树影后再回到日照。复用此前 H3 的九张材质样本。",style="Unified Lead")

    overview=Image.open(work/"external-side-detail.jpg")
    frame=Image.open(work/"external-side-window.jpg")
    wide=overview.width
    figure=Image.new("RGB",(wide,3*170+142),"#102531")
    for j,i in enumerate((0,3,5)):
        figure.paste(overview.crop((0,i*170,wide,(i+1)*170)),(0,j*170))
    figure.paste(frame.crop((0,142,wide,284)),(0,510))
    proof=work/"word-proof.jpg"
    figure.save(proof,quality=95)
    plate=doc.add_paragraph(style="Unified Figure")
    plate.alignment=WD_ALIGN_PARAGRAPH.CENTER
    img=plate.add_run().add_picture(str(proof),width=Inches(4.95))
    img._inline.docPr.set("descr","同秒实拍修前与换漆后。正文三行是亮、暗、再亮，末行是金属窗框放大。")
    doc.add_paragraph("图 171　1.00、4.08、5.92 秒整车对照和 3.00 秒窗框局部。左为实拍，右为修后。",style="Unified Caption")

    old=data["direct_matte_transfer"]
    parts=data["parts"]
    for title,body in (
        ("复用","三段光照色样和配光计算、原 H3 VAE、隔离秩三及 Hypit。反光时序由实拍驱动。"),
        ("重标",f"在第 72 帧重标漆件和玻璃、灯壳、轮毂等保护件，用光流传播至 144 帧。只把旧蒙版套到车头，和重标蒙版交并比中位数 {old['median_iou_to_relabelled_matte']:.1%}。"),
        ("窗框",f"窄窗沿修版保留全分辨率引导色。A 柱和车顶金属窗沿红色增量中位数 {parts['near_a_pillar']['red_change_p50']:.1f}、{parts['roof_rail']['red_change_p50']:.1f}/255。密封条随玻璃保护。"),
        ("结论","本条侧前机位在重新标注部件后通过整段复看。共同的材质和编解码方法能迁移，原前视蒙版不能直接沿用。"),
    ):
        p=doc.add_paragraph(style=existing[3].style)
        p.add_run(title+"　").bold=True
        p.add_run(body)
    p=doc.add_paragraph(style=existing[-1].style)
    for label,url in (
        ("完整修前视频",MEDIA+"external-side-original.mp4"),
        ("完整修后视频",MEDIA+"external-side-garnet-latent.mp4"),
        ("窗框、蒙版和实测",ARTIFACT_ROOT+"research/dual-video-intake/README.md"),
    ):
        if p._p.xpath("./w:hyperlink"):
            p.add_run("　")
        link(p,label,url,False)
    doc.save(work/source.name)
    print(work/source.name)


def render_point_matte_update():
    work = ROOT / ".runtime/external-point-matte"
    data = json.loads((work / "rear-point-results.json").read_text())
    decision = data.get("visual_review")
    if not isinstance(decision, dict) or decision.get("status") != "accepted":
        raise ValueError("The source clip requires a visual acceptance decision before release.")
    source, doc, _ = editable_section()
    if any(mark.get(qn("w:name")) == "external_point_matte" for mark in doc._element.xpath(".//w:bookmarkStart")):
        raise ValueError("The point-matte result is already present.")
    previous = doc.paragraphs[-1]
    previous.add_run("　")
    link(previous, "侧后单点蒙版 · 第 97 页", "external_point_matte")
    kicker = doc.add_paragraph("第 14 章　单点自动分区　", style="Unified Kicker")
    kicker.paragraph_format.page_break_before = True
    kicker.paragraph_format.keep_with_next = True
    link(kicker, "目录", "toc")
    heading = doc.add_paragraph("侧后实拍的单点蒙版与人工对照", style="Heading 2")
    bookmark(doc, heading, "external_point_matte")
    doc.add_paragraph(
        "同一条林道侧后实拍，原始 60 fps 连续 144 帧按 24 fps 播放。单点选车后分出车漆、窗框、玻璃、密封条、尾灯和轮毂。"
        "两组分别使用各自的蒙版，经原 H3 VAE、隔离秩三与 Hypit 出片。",
        style="Unified Lead",
    )
    proof = work / "point-word-figure.jpg"
    with Image.open(work / "rear-point-detail.jpg") as clip, Image.open(work / "rear-point-masks.jpg") as mask:
        row_h = clip.height // 7
        mask_row_h = mask.height // 7
        rows = (clip.crop((0, row_h, clip.width, 2*row_h)), clip.crop((0, 4*row_h, clip.width, 5*row_h)),
                mask.crop((0, 4*mask_row_h, mask.width, 5*mask_row_h)))
        panel = Image.new("RGB", (clip.width, sum(row.height for row in rows)), "#102631")
        offset = 0
        for row in rows:
            panel.paste(row, (0, offset))
            offset += row.height
        panel.save(proof, quality=95)
    plate = doc.add_paragraph(style="Unified Figure")
    plate.alignment = WD_ALIGN_PARAGRAPH.CENTER
    figure = plate.add_run().add_picture(str(proof), width=Inches(6.0))
    figure._inline.docPr.set("descr", "同秒实拍、手工描边成片与单点成片，末行对照两组漆面和保护区。")
    doc.add_paragraph("图 172　0.75、3.50 秒成片和 3.50 秒蒙版。第二、三列分别为手工与单点路径。", style="Unified Caption")
    t = data["local_mask_wall_s"]
    q = data["masks"]
    for label, body in (
        ("自动", "两类本地分割模型选车和分件，双向光流补中间帧。窗边用玻璃轮廓及窄带划出密封条与可写金属。"),
        ("计时", f"单点至蒙版 {t['automatic']:.2f} 秒，手工描边加传播 {t['manual']:.2f} 秒，节省 {t['seconds_saved']:.2f} 秒。采用本轮助手手工录入作为对照。"),
        ("精度", f"车漆、玻璃和轮毂交并比中位数 {q['paint']['median_iou']:.1%}、{q['glass']['median_iou']:.1%}、{q['wheel']['median_iou']:.1%}。金属窗框和密封条仅 {q['metal']['median_iou']:.1%}、{q['seal']['median_iou']:.1%}。"),
        ("范围", "此条侧后片验证了单点流程与实际出片。车窗框和密封边存在口径和位置差异，投入新素材时单列这些保护区复核。"),
    ):
        paragraph = doc.add_paragraph(style="Normal")
        paragraph.add_run(label + "　").bold = True
        paragraph.add_run(body)
    refs = doc.add_paragraph(style=previous.style)
    revise_links(refs, (
        ("原片", MEDIA + "rear-point-camera.mp4"),
        ("手工成片", MEDIA + "rear-point-manual.mp4"),
        ("单点成片", MEDIA + "rear-point-automatic.mp4"),
        ("图证及实测", ARTIFACT_ROOT + "research/dual-video-intake/README.md"),
    ))
    output = work / source.name
    doc.save(output)
    print(output)


def render_painted_rail_update():
    work = ROOT / ".runtime/external-painted-rail"
    evidence = json.loads((work / "rail-results.json").read_text())
    if evidence.get("quality") != "accepted":
        raise ValueError("Review the complete rail export before publishing the report.")
    source, doc, _ = editable_section()
    cover = [doc.paragraphs[0], *doc.tables[0].cell(2, 1).paragraphs]
    for paragraph in cover:
        for run in paragraph.runs:
            if "2026 年 12 月 10 日" in run.text:
                run.text = run.text.replace("2026 年 12 月 10 日", "2026 年 12 月 11 日")
    paragraphs = doc.paragraphs
    position = next(i for i, paragraph in enumerate(paragraphs)
                    if any(mark.get(qn("w:name")) == "external_point_matte"
                           for mark in paragraph._p.xpath("./w:bookmarkStart")))
    lead, figure, caption, method, timing, optics, limits, sources = paragraphs[position+1:position+9]
    lead.runs[0].text = (
        "同一条六秒林道侧后实拍。一次点击锁定车辆，将 4K 原素材与交付画面逐帧配准，"
        "修整后半段发灰的金属窗沿。黑色密封条、玻璃和尾灯沿原片保护。"
    )
    revise_figure(doc, figure, work / "rail-word.jpg",
                  "4.50、5.67 和 5.958 秒的 4K 原素材、修前成片与修后成片同位置放大。")
    caption.runs[0].text = "图 172　晚段三个时刻的同秒放大。三栏依次为 4K 原素材、修前和修后。"
    before, after = evidence["before"], evidence["after"]
    wall = evidence["click"]["browser_point_to_ack_seconds"] + evidence["mask_run"]["mask_model_and_tracking_wall_s"]
    registered = evidence["registration"]["frames"]
    lens = evidence["source_emitter"]["emitter"]
    old_iou = evidence["fixed_manual_iou"]["before"]
    new_iou = evidence["fixed_manual_iou"]["after"]
    rows = (
        ("窗口边界", "用原片像素和部件预测确认可着色金属。窄边沿邻近漆面补漫反射色度，"
                    "明暗变化沿用实拍。原 H3 VAE 编解码和隔离秩三写入后由 Hypit 输出。"),
        ("计时与覆盖", f"单点到蒙版 {wall:.2f} 秒，原手工标注与传播耗时 110.51 秒。"
                     f"后半段窗沿非高光区域的变色覆盖率 P10 从 {before['late_diffuse_coverage_p10']:.1%}"
                     f" 到 {after['late_diffuse_coverage_p10']:.1%}。4K 配准覆盖 {len(registered)} 帧。"),
        ("光学保护", f"后半段窗沿亮度纹理相关系数 P10 为 {after['late_texture_correlation_p10']:.3f}，"
                    f"高光逐帧亮度均差 P95 为 {after['late_highlight_luma_mae_p95']:.2f}/255。"
                    f"原片可见灯芯逐帧 RGB 均差 P95 为 {lens['after_rgb_mae_p95']:.2f}/255。"),
        ("参考口径", f"沿用旧手工轮廓时，窗沿、密封条、尾灯交并比中位数分别为 "
                    f"{old_iou['metal']['median_iou']:.1%}→{new_iou['metal']['median_iou']:.1%}、"
                    f"{old_iou['seal']['median_iou']:.1%}→{new_iou['seal']['median_iou']:.1%}、"
                    f"{old_iou['light']['median_iou']:.1%}→{new_iou['light']['median_iou']:.1%}。"
                    "部分旧轮廓与原片可见边缘有偏移，本次保留 4K 同秒图和固定区域回读。"),
    )
    for paragraph, (label, body) in zip((method, timing, optics, limits), rows, strict=True):
        paragraph.runs[0].text = label + "　"
        paragraph.runs[1].text = body
    revise_links(sources, (
        ("修前完整视频", MEDIA + "rear-painted-rail-before.mp4"),
        ("修后完整视频", MEDIA + "rear-painted-rail-after.mp4"),
        ("同秒放大", ARTIFACT_ROOT + "research/dual-video-intake/rear-painted-rail-detail.jpg"),
        ("实测数据", ARTIFACT_ROOT + "research/dual-video-intake/rear-painted-rail-results.json"),
    ))
    output = work / source.name
    doc.save(output)
    print(output)


def render_cross_model_update():
    work = ROOT / ".runtime/external-cross-car"
    evidence = json.loads((work / "rear-cross-model-results.json").read_text())
    if evidence.get("quality") != "accepted":
        raise ValueError("The complete cross-model export must pass review before publication.")
    source, doc, _ = editable_section()
    locator = "external_cross_model_rail"
    title = "侧后实拍跨车型换漆复验"
    previous = [p for p in doc.paragraphs if p.style.name == "Unified Toc"][-1]
    following = next(p for p in doc.paragraphs if p._p is previous._p.getnext())
    entry = following.insert_paragraph_before(style=previous.style)
    entry._p.replace(entry._p.get_or_add_pPr(), deepcopy(previous._p.pPr))
    entry.add_run("14.1　")
    link(entry, title, locator)
    entry.add_run("\t98")
    previous_sources = doc.paragraphs[-1]
    previous_sources.add_run("　")
    link(previous_sources, "跨车型复验 · 第 98 页", locator)

    kicker = doc.add_paragraph("第 14 章　原片配准与部件保护　", style="Unified Kicker")
    kicker.paragraph_format.page_break_before = True
    kicker.paragraph_format.keep_with_next = True
    link(kicker, "目录", "toc")
    heading = doc.add_paragraph(title, style="Heading 2")
    bookmark(doc, heading, locator)
    doc.add_paragraph(
        "新素材为奔驰 380 SL 林道侧后实拍。连续取 144 帧，统一为 24 fps、6 秒。只点一次车，两组共用该坐标。"
        "原素材为 1080 × 1920，裁切并配准到交付帧，保留树影和亮处交替时的车身纹理。",
        style="Unified Lead",
    )
    figure = doc.add_paragraph(style="Unified Figure")
    picture = figure.add_run().add_picture(str(work / "rear-cross-model-word.jpg"), width=Inches(6.25))
    picture._inline.docPr.set("descr", "同一时刻的原片、旧规则成片与补齐保护规则后的成片，展示漆面、窗沿、车牌与尾灯。")
    doc.add_paragraph("图 173　原片、旧规则和修正版的同秒放大。白色尖亮带保留原片亮度。", style="Unified Caption")
    before, after = evidence["direct"]["summary"], evidence["final"]["summary"]
    def worst_seal(arm):
        return max(frame["witness"]["seal"]["rgb_mae"] for frame in evidence[arm]["by_frame"]
                   if "seal" in frame["witness"])

    for label, body in (
        ("旧规则", "车身分件、原片配准和金属窗沿补色能直接运行。旧保护规则在车牌及个别琥珀色尾灯处漏检，成片退回。"),
        ("改动", "从原片寻找相邻红灯芯、琥珀发光边、两灯之间的车牌和亮金属旁的黑色窄线。"
         "自动加到保护区，再用实拍亮度约束反光。原 H3 VAE 在 ModelArts 编解码，隔离秩三写入潜变量，Hypit 输出成片。"),
        ("同口径读数", f"后半段窗沿非高光覆盖率 P10 为 {after['late_rail_diffuse_coverage_p10']:.1%}。"
         f"窗沿高光亮度均差 P95 从 {before['highlight_luma_mae_p95']:.2f} 降至 {after['highlight_luma_mae_p95']:.2f}/255。"
         f"可见发光像素 RGB 均差 P95 从 {before['emitter_rgb_mae_p95']:.2f} 降至 {after['emitter_rgb_mae_p95']:.2f}/255。"
         f"六个固定时刻中，黑边最差一处的 RGB 均差从 {worst_seal('direct'):.2f} 降至 {worst_seal('final'):.2f}/255。"),
        ("验收范围", "修正版通过本条整段复核。重新计算部件蒙版时无需手工描边。"
         "本次没有新增 H3 主模型参考图，复用九张存档材质样图，没有逐帧配对。"),
    ):
        paragraph = doc.add_paragraph(style="Normal")
        paragraph.add_run(label + "　").bold = True
        paragraph.add_run(body)
    sources = doc.add_paragraph(style="Unified Link")
    revise_links(sources, (
        ("原片", MEDIA + "rear-cross-model-original.mp4"),
        ("旧规则", MEDIA + "rear-cross-model-direct.mp4"),
        ("修正版", MEDIA + "rear-cross-model-after.mp4"),
        ("放大图与实测", ARTIFACT_ROOT + "research/dual-video-intake/README.md#侧后实拍跨车型换漆复验"),
        ("实拍来源", evidence["source"]["source_asset"]),
    ))
    output = work / source.name
    doc.save(output)
    print(output)


def render_cross_model_rail_review():
    work = ROOT / ".runtime/external-cross-car/coverage"
    evidence = json.loads((work / "rear-cross-model-rail-results.json").read_text())
    if evidence.get("quality") != "accepted":
        raise ValueError("The revised rail export must pass review before publication.")
    source, doc, _ = editable_section()
    position = next(i for i, paragraph in enumerate(doc.paragraphs)
                    if any(mark.get(qn("w:name")) == "external_cross_model_rail"
                           for mark in paragraph._p.xpath("./w:bookmarkStart")))
    lead, figure, caption, diagnosis, method, metrics, scope, links = doc.paragraphs[position+1:position+9]
    lead.runs[0].text = (
        "沿用同一条奔驰 380 SL 侧后实拍、同一次点车、同一批自动蒙版和原 H3 潜变量。"
        "复查后半段窗沿覆盖率从 90.7% 降到 86.4% 的具体位置，再修整成片交界处的底色。"
    )
    revise_figure(doc, figure, work / "rear-cross-model-rail-detail.jpg",
                  "奔驰 380 SL 窗沿局部。四个时刻分别对比原片、上一版和补色版。")
    caption.runs[0].text = "图 173　窗沿同秒放大。从左到右为原片、补色前、补色后。"
    stage, before, after = evidence["stage_replay"], evidence["before"], evidence["after"]
    total = sum(stage[k] for k in ("held_guard", "insufficient_before_chroma_guard",
                                   "chroma_guard_crossed_threshold", "final_subsample_and_codec_crossed_threshold"))
    readings = (
        ("归因", f"指标已经排除原片尖亮高光。后半段 {total:,} 个像素次从达标跌到门槛以下。"
         f"其中 {stage['held_guard']:,} 个在保护区，{stage['insufficient_before_chroma_guard']:,} 个在限色前已不足，"
         f"{stage['chroma_guard_crossed_threshold']:,} 个在边界限色时跌落，"
         f"{stage['final_subsample_and_codec_crossed_threshold']:,} 个在最终色度采样和编码时跌落。"),
        ("处理", "同一个 2×2 色彩采样会混入金属和玻璃或黑边。只给确认可写的非高光金属补入少量色度，"
         "在黑边附近降低补色幅度。沿用 ModelArts 原 H3 VAE 与隔离秩三的实际解码结果，重新由 Hypit 出片。"),
        ("同口径读数", f"后半段窗沿覆盖率 P10 从 {before['late_rail_diffuse_coverage_p10']:.1%} 回到 {after['late_rail_diffuse_coverage_p10']:.1%}。"
         f"窗沿高光亮度均差 P95 为 {after['highlight_luma_mae_p95']:.2f}/255，尾灯保护区与补色前逐像素相同。"
         f"黑边六个时刻最差的 RGB 均差为 {evidence['protected_dark_seal_witness_worst_rgb_mae']['after']:.2f}/255。"),
        ("范围", "整条 144 帧复核通过。灯边、黑边及强反光的保护沿用原片证据，"
         "部分与黑边共用色彩采样的窄金属仍保守上色。本轮只处理这一条视频。"),
    )
    for paragraph, (label, detail) in zip((diagnosis, method, metrics, scope), readings, strict=True):
        paragraph.runs[0].text = label + "　"
        paragraph.runs[1].text = detail
    revise_links(links, (
        ("原片", MEDIA + "rear-cross-model-original.mp4"),
        ("补色前", MEDIA + "rear-cross-model-after.mp4"),
        ("补色后", MEDIA + "rear-cross-model-rail-after.mp4"),
        ("同秒放大", ARTIFACT_ROOT + "research/dual-video-intake/rear-cross-model-rail-detail.jpg"),
        ("归因图", ARTIFACT_ROOT + "research/dual-video-intake/rear-cross-model-rail-diagnosis.jpg"),
        ("逐帧数据", ARTIFACT_ROOT + "research/dual-video-intake/rear-cross-model-rail-results.json"),
    ))
    output = work / source.name
    doc.save(output)
    print(output)


def render_cross_model_rail_target():
    work = ROOT / ".runtime/external-cross-car/rail-target"
    evidence = json.loads((work / "rear-cross-model-rail-target-results.json").read_text())
    if evidence.get("quality") != "accepted":
        raise ValueError("Review the complete export and the final seal before publication.")
    source, doc, _ = editable_section()
    position = next(i for i, paragraph in enumerate(doc.paragraphs)
                    if any(mark.get(qn("w:name")) == "external_cross_model_rail"
                           for mark in paragraph._p.xpath("./w:bookmarkStart")))
    lead, figure, caption, diagnosis, method, metrics, scope, links = doc.paragraphs[position+1:position+9]
    lead.runs[0].text = (
        "沿用奔驰 380 SL 的 144 帧、原点击、自动蒙版和原 H3 潜变量。"
        "后半段窗沿覆盖率 P10 的目标为 90.7%，并逐像素复核 5.958 秒黑边与全段尾灯。"
    )
    revise_figure(doc, figure, work / "rear-cross-model-5p958.jpg",
                  "第 144 帧的原片、修前和修后。下排放大后窗黑边与金属底色的交界。")
    caption.runs[0].text = "图 173　5.958 秒同位置放大。三栏依次为原片、修前和修后。"
    before, after = evidence["summary"]["before"], evidence["summary"]["after"]
    last = evidence["frames"]["after"][-1]
    dark = evidence["stage"][-1]
    readings = (
        ("归因", "先前复查发现，多数漏色来自边界限色和最终编码。本轮逐帧对比同片已交付的颜色与 H3 解码后合成的颜色。"
         "即使一个 2×2 采样内全是可写像素，窄金属的颜色也可能被周围取样稀释。"),
        ("处理", "只在该采样完全可写且远离原片暗边及尾灯的已确认金属上，沿原编辑色向有限补偿。"
         "保留原亮度与尖亮反光，保持同一 ModelArts 原 H3 VAE 和隔离秩三解码结果，由 Hypit 重新导出。"),
        ("读数", f"后半段窗沿覆盖率 P10 从 {before['late_rail_diffuse_coverage_p10']:.1%} 到 {after['late_rail_diffuse_coverage_p10']:.1%}。"
         f"最后一帧覆盖率为 {last['diffuse_coverage_at_12']:.1%}，补回 {dark['pixels_gained_same_scope']} 个达标像素。"
         f"该帧 {dark['black_sample_pixels']:,} 个自动暗边取样像素及独立黑边取样的 RGB 与修前逐像素相同。"),
        ("验收", f"全段尾灯保护区 RGB 与修前一致。窗沿高光亮度均差 P95 为 {after['highlight_luma_mae_p95']:.2f}/255。"
         "只验收本条连续镜头，前后视频同为六秒，24 fps。"),
    )
    for paragraph, (label, text) in zip((diagnosis, method, metrics, scope), readings, strict=True):
        paragraph.runs[0].text = label + "　"
        paragraph.runs[1].text = text
    revise_links(links, (
        ("原片", MEDIA + "rear-cross-model-original.mp4"),
        ("修前完整视频", MEDIA + "rear-cross-model-rail-after.mp4"),
        ("修后完整视频", MEDIA + "rear-cross-model-rail-target.mp4"),
        ("5.958 秒放大", ARTIFACT_ROOT + "research/dual-video-intake/rear-cross-model-5p958.jpg"),
        ("逐帧数据", ARTIFACT_ROOT + "research/dual-video-intake/rear-cross-model-rail-target-results.json"),
    ))
    target = work / source.name
    doc.save(target)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--shadow-uniform", action="store_true")
    mode.add_argument("--material-boundary", action="store_true")
    mode.add_argument("--panel-light", action="store_true")
    mode.add_argument("--side-transfer", action="store_true")
    mode.add_argument("--point-matte", action="store_true")
    mode.add_argument("--painted-rail", action="store_true")
    mode.add_argument("--cross-model", action="store_true")
    mode.add_argument("--cross-model-rail-review", action="store_true")
    mode.add_argument("--cross-model-rail-target", action="store_true")
    args = parser.parse_args()
    if args.cross_model_rail_target:
        render_cross_model_rail_target()
    elif args.cross_model_rail_review:
        render_cross_model_rail_review()
    elif args.cross_model:
        render_cross_model_update()
    elif args.painted_rail:
        render_painted_rail_update()
    elif args.point_matte:
        render_point_matte_update()
    elif args.side_transfer:
        render_side_transfer_update()
    elif args.panel_light:
        render_panel_light_update()
    elif args.material_boundary:
        render_material_update()
    elif args.shadow_uniform:
        render_shadow_update()
    else:
        render_update()

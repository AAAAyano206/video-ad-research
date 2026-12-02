"""Build traceable review sheets from the actual six-second Hypit deliveries."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from html import escape
import json
from os.path import relpath
from pathlib import Path
from shutil import which
import subprocess
from urllib.parse import quote

from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
TRACK = HERE.parent / "fresh100/structure-evidence/master-structure.json"
FPS = 24
FRAME_COUNT = 144
REVIEW_SIZE = (576, 384)
SAMPLES = (0, 18, 36, 60, 84, 108, 134, 143)
COLUMNS = 4
TILE = (192, 128)
ZOOM = (192, 99)
MAX_TEMPORAL_WINDOWS = 3
WINDOW_RADIUS = 2
FONT_PATHS = (
    Path("/System/Library/Fonts/Hiragino Sans GB.ttc"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
)
REGIONS = {"door": "门板", "hood": "机盖", "glass": "玻璃", "wheel": "轮毂"}
METRICS = {
    "requested_color_coverage": "换色覆盖",
    "requested_neutral_tone": "目标亮度与中性色",
    "reflection_luminance_span_retained": "明暗和反光层次",
    "paint_not_flat_clipped": "暗部或高光细节",
    "color_flash_temporal": "颜色跳变",
    "luma_flash_temporal": "明暗跳变",
    "reflection_flash_temporal": "反光跳变",
    "shape_and_color_preserved_after_grade": "轮廓与色彩保留",
    "keeps_expected_color_and_details_through_grade": "统一光色下的形状细节",
}


def label_for(check: str) -> str:
    region, _, metric = check.partition("_")
    if region in REGIONS and metric in METRICS:
        return f"{REGIONS[region]}{METRICS[metric]}"
    return {
        "fixed_background_camera_path": "原运镜和背景对齐",
        "scene_light_matches_declared_h3_reference": "实际光色与标注一致",
    }.get(check, check)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def artifact(folder: Path, record: dict) -> tuple[Path, str]:
    path = (folder / record["file"]).resolve()
    if not path.is_relative_to(folder):
        raise ValueError(f"Delivery path is outside the verified delivery folder: {path}")
    sha = digest(path)
    if sha != record["file_sha256"]:
        raise ValueError(f"Delivery changed after Hypit verification: {path}")
    return path, sha


def images(ffmpeg: str, path: Path, indices: tuple[int, ...]) -> dict[int, Image.Image]:
    width, height = REVIEW_SIZE
    select = "+".join(f"eq(n\\,{index})" for index in indices)
    decoded = subprocess.run(
        [ffmpeg, "-v", "error", "-threads", "1", "-i", str(path), "-an", "-filter_threads", "1",
         "-vf", f"select={select},scale={width}:{height}:flags=lanczos",
         "-pix_fmt", "rgb24", "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"],
        capture_output=True, check=True, timeout=45,
    ).stdout
    length = width * height * 3
    if len(decoded) != length * len(indices):
        raise ValueError(f"Missing same-frame visual samples in {path}")
    return {i: Image.frombytes("RGB", REVIEW_SIZE, decoded[start:start + length])
            for i, start in zip(indices, range(0, len(decoded), length), strict=True)}


def track_crops(master_sha: str) -> list[tuple[int, int, int, int]]:
    data = json.loads(TRACK.read_text())
    if data["h3_master_sha256"] != master_sha or data["frames"] != FRAME_COUNT:
        raise ValueError("The archived car tracking belongs to a different master.")
    tracks = {row["frame"]: row["track_box"] for row in data["frame_observations"]}
    width, height = REVIEW_SIZE
    scale_x = width / data["rgb_dimensions"][0]
    scale_y = height / data["rgb_dimensions"][1]
    crops = []
    for index in range(FRAME_COUNT):
        left, top, right, bottom = tracks[index]
        pad_x = max(3, round(.04 * (right - left)))
        pad_y = max(3, round(.08 * (bottom - top)))
        crops.append((max(0, round((left - pad_x) * scale_x)), max(0, round((top - pad_y) * scale_y)),
                      min(width, round((right + pad_x) * scale_x)),
                      min(height, round((bottom + pad_y) * scale_y))))
    return crops


def font(size: int) -> ImageFont.ImageFont:
    for path in FONT_PATHS:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def contact_sheet(path: Path, order: dict, before: dict[int, Image.Image], after: dict[int, Image.Image],
                  crops: list[tuple[int, int, int, int]]) -> None:
    gap = 13
    cell_width = 2 * TILE[0] + 4
    cell_height = TILE[1] + ZOOM[1] + 35
    rows = (len(SAMPLES) + COLUMNS - 1) // COLUMNS
    canvas = Image.new("RGB", (COLUMNS * (cell_width + gap) + gap, 62 + rows * (cell_height + gap)), "#eaf0f3")
    draw = ImageDraw.Draw(canvas)
    time_font = font(16)
    draw.text((gap, 5), f"{order['id']} · {order['paint_zh']} / {order['light_zh']}",
              fill="#122b3c", font=font(25))
    draw.text((gap, 38), "每格左侧为银灰母版，右侧为 Hypit 成片。上方是完整画面，下方是同框车体放大。",
              fill="#345369", font=font(17))
    for sequence, index in enumerate(SAMPLES):
        x = gap + sequence % COLUMNS * (cell_width + gap)
        y = 62 + sequence // COLUMNS * (cell_height + gap)
        for side, current in enumerate((before[index], after[index])):
            left = x + side * (TILE[0] + 4)
            canvas.paste(current.resize(TILE, Image.Resampling.LANCZOS), (left, y))
            enlarged = ImageOps.pad(current.crop(crops[index]), ZOOM, method=Image.Resampling.LANCZOS, color="#e2ebee")
            canvas.paste(enlarged, (left, y + TILE[1] + 3))
        draw.text((x + 2, y + TILE[1] + ZOOM[1] + 6), f"{index / FPS:.2f} s · f{index:03d}",
                  fill="#193e57", font=time_font)
    temporary = path.with_suffix(".part.jpg")
    canvas.save(temporary, quality=91, optimize=True, subsampling=0)
    temporary.replace(path)


def review_alerts(result: dict) -> dict:
    warnings = {item["check"]: item for item in result.get("warnings", [])}
    failed = [key for key, value in result["checks"].items() if value is False]
    alerts, centers = [], {}
    for key in dict.fromkeys([*failed, *warnings]):
        warning = warnings.get(key, {})
        frames = sorted(set(warning.get("frames", [])))
        hard = set(warning.get("frames_above_per_frame_limit", []))
        if not hard.issubset(frames) or any(type(i) is not int or not 0 <= i < FRAME_COUNT for i in frames):
            raise ValueError(f"Malformed QA frame evidence for {key}")
        alerts.append({"check": key, "label": label_for(key), "gate_failed": key in failed, "frames": frames,
                       "frames_above_per_frame_limit": sorted(hard)})
        if key not in failed or not key.endswith("_temporal"):
            continue
        region, feature = key.removesuffix("_temporal").split("_", 1)
        samples = result["paint"][region][feature]["gain_per_frame_rgb"]
        for frame in frames:
            if not 0 < frame < len(samples) - 1:
                raise ValueError(f"Temporal QA alert has no adjacent measurement at frame {frame}.")
            size = abs(samples[frame - 1] - 2 * samples[frame] + samples[frame + 1])
            rank = (frame in hard, size, -frame)
            centers[frame] = max(rank, centers.get(frame, rank))
    windows = []
    for center in sorted(centers, key=centers.get, reverse=True):
        if any(abs(center - item["center"]) <= WINDOW_RADIUS for item in windows):
            continue
        neighbors = list(range(max(0, center - WINDOW_RADIUS), min(FRAME_COUNT, center + WINDOW_RADIUS + 1)))
        windows.append({"center": center, "frames": neighbors,
                        "checks": [item["check"] for item in alerts if item["gate_failed"]
                                   and item["check"].endswith("_temporal") and center in item["frames"]]})
        if len(windows) == MAX_TEMPORAL_WINDOWS:
            break
    return {"alerts": alerts, "temporal_windows": sorted(windows, key=lambda item: item["center"])}


def temporal_sheet(path: Path, order: dict, windows: list[dict], before: dict[int, Image.Image],
                   after: dict[int, Image.Image], crops: list[tuple[int, int, int, int]]) -> None:
    width, height = 225, 114
    gap = 10
    header = 72
    row_height = 2 * height + 62
    columns = 2 * WINDOW_RADIUS + 1
    canvas = Image.new("RGB", (columns * (width + gap) + gap, header + len(windows) * row_height), "#eaf0f3")
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 7), f"{order['id']} · 自动时序门槛未通过的相邻原帧", font=font(24), fill="#122b3c")
    draw.text((gap, 41), "上排银灰母版，下排 Hypit 成片。彩框是指标标记的中心帧。",
              font=font(17), fill="#345369")
    stamp = font(15)
    for row, item in enumerate(windows):
        y = header + row * row_height
        draw.text((gap, y), " / ".join(map(label_for, item["checks"])), font=stamp, fill="#345369")
        for column, index in enumerate(item["frames"]):
            x = gap + column * (width + gap)
            for side, pictures in enumerate((before, after)):
                top = y + 26 + side * (height + 4)
                frame = ImageOps.pad(pictures[index].crop(crops[index]), (width, height),
                                     method=Image.Resampling.LANCZOS, color="#e2ebee")
                canvas.paste(frame, (x, top))
            if index == item["center"]:
                draw.rectangle((x-2, y+24, x+width+1, y+28+2*height+4), outline="#bd6222", width=2)
            draw.text((x, y + 2 * height + 38), f"f{index:03d} · {index / FPS:.3f} s", font=stamp, fill="#193e57")
    temporary = path.with_suffix(".part.jpg")
    canvas.save(temporary, quality=90, optimize=True, subsampling=0)
    temporary.replace(path)


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>同母版变体审片</title>
<style>
* { box-sizing:border-box; }
body { background:#edf2f5; color:#122a3d; margin:0 auto; max-width:1280px; padding:1rem;
       font:16px/1.5 system-ui,sans-serif; }
h1, p { margin:.45rem 0; }
.toolbar,.videos { display:flex; gap:.65rem; flex-wrap:wrap; margin:.75rem 0; }
button,select { background:white; color:inherit; padding:.4rem .65rem; border:1px solid #a6bec9;
                border-radius:.3rem; font:inherit; }
figure { min-width:245px; flex:1; margin:0; }
figcaption { padding:.25rem 0; }
video { display:block; width:100%; background:#142a3a; }
img { display:block; margin-top:1rem; width:100%; }
label { display:flex; gap:.4rem; align-items:center; }
a { color:#155172; }
details { margin:.5rem 0; }
.alert { display:flex; gap:.5rem; flex-wrap:wrap; align-items:center; margin:.4rem 0; }
</style>
<h1>同母版变体审片</h1>
<p>看两边完整的 6 秒，再逐秒检查门板、机盖、灯缘、窗线和轮毂。</p>
<div class="toolbar"><label>样片 <select id="picker">OPTIONS</select></label>
<button type="button" id="play">同步播放</button><button type="button" id="pause">暂停</button>
<button type="button" id="start">回到开头</button>
<label>速度 <select id="rate"><option>1</option><option>0.5</option><option>0.25</option></select></label>
<a id="file" href="#">打开交付原文件</a></div>
<div class="videos">
<figure><figcaption>银灰母版</figcaption><video id="master" src="MASTER" preload="metadata" playsinline muted></video></figure>
<figure><figcaption id="title">Hypit 成片</figcaption><video id="variant" preload="metadata" playsinline controls></video></figure>
</div>
<div class="toolbar" id="times">TIMES</div>
<section id="qa" hidden><h2>自动体检标记</h2>
<p>点击帧号核对原片。标记用于定位画面，整段观感仍待确认。</p>
<div id="qaOrders"></div><a id="motionLink" href="#"><img id="motionSheet" alt="未通过时序门槛的相邻原帧"></a>
</section>
<a id="sheetLink" href="#"><img id="sheet" alt="同秒对照及跟踪车体放大图"></a>
<script type="application/json" id="qaData">QADATA</script>
<script>
const master=document.querySelector('#master'), variant=document.querySelector('#variant');
const picker=document.querySelector('#picker'), image=document.querySelector('#sheet');
const rate=document.querySelector('#rate'), reports=JSON.parse(document.querySelector('#qaData').textContent);
let qaEnd=null;
const clock=(seconds)=>{ variant.currentTime=seconds; master.currentTime=seconds; };
const sync=()=>{ if(Math.abs(master.currentTime-variant.currentTime)>.055) master.currentTime=variant.currentTime; };
function jump(frame){ qaEnd=null; variant.pause(); clock(frame/24); }
function showWindow(item){
  jump(item.frames[0]);
  qaEnd=(item.frames[item.frames.length-1]+1)/24;
  rate.value='0.25'; variant.playbackRate=.25; master.playbackRate=.25;
  variant.play().catch(()=>{qaEnd=null;});
}
function alerts(id){
  const report=reports[id], section=document.querySelector('#qa'), list=document.querySelector('#qaOrders');
  const motion=document.querySelector('#motionLink'), sheet=document.querySelector('#motionSheet');
  section.hidden=!report;
  list.replaceChildren();
  motion.hidden=true;
  if(!report) return;
  if(!report.alerts.length){
    const none=document.createElement('p');
    none.textContent='当前体检回执没有标记帧。';
    list.append(none);
  }
  const windows=document.createElement('div');
  windows.className='toolbar';
  for(const item of report.temporal_windows){
    const button=document.createElement('button');
    button.textContent='慢放 f'+item.frames[0]+'–'+item.frames[item.frames.length-1]+'（中心 '+item.center+'）';
    button.onclick=()=>showWindow(item);
    windows.append(button);
  }
  list.append(windows);
  const details=document.createElement('details'), heading=document.createElement('summary');
  heading.textContent='查看全部标记和检查项';
  details.append(heading);
  for(const alert of report.alerts){
    const row=document.createElement('div'), label=document.createElement('label');
    row.className='alert';
    label.textContent=(alert.gate_failed?'自动检查未通过 · ':'自动提示 · ')+alert.label;
    label.title=alert.check;
    if(alert.frames.length){
      const points=document.createElement('select'), go=document.createElement('button');
      for(const frame of alert.frames){
        const option=document.createElement('option');
        option.value=frame;
        option.textContent='f'+String(frame).padStart(3,'0')+' · '+(frame/24).toFixed(3)+' s'+
          (alert.frames_above_per_frame_limit.includes(frame)?' · 超过单帧限值':'');
        points.append(option);
      }
      points.onchange=()=>jump(+points.value);
      go.textContent='跳到标记';
      go.onclick=()=>jump(+points.value);
      label.append(points);
      row.append(label,go);
    } else {
      label.append(' · 回执无指定帧');
      row.append(label);
    }
    details.append(row);
  }
  if(report.alerts.length) list.append(details);
  if(report.temporal_sheet){
    motion.href=report.temporal_sheet; sheet.src=report.temporal_sheet;
    motion.hidden=false;
  }
}
function change(){
  const item=picker.selectedOptions[0];
  qaEnd=null;
  master.pause(); master.currentTime=0;
  variant.src=item.dataset.video; image.src=item.dataset.sheet;
  document.querySelector('#sheetLink').href=item.dataset.sheet;
  document.querySelector('#file').href=item.dataset.video;
  document.querySelector('#title').textContent='Hypit 成片 · '+item.textContent;
  alerts(item.value);
  history.replaceState(null,'','#'+item.value);
}
const initial=[...picker.options].find(option=>'#'+option.value===location.hash);
if(initial) picker.value=initial.value;
picker.addEventListener('change',change);
document.querySelector('#play').onclick=()=>{ qaEnd=null; if(variant.ended) clock(0); variant.play().catch(()=>{}); };
document.querySelector('#pause').onclick=()=>{ qaEnd=null; variant.pause(); };
document.querySelector('#start').onclick=()=>jump(0);
rate.onchange=(event)=>{
  variant.playbackRate=event.target.value; master.playbackRate=variant.playbackRate;
};
document.querySelectorAll('#times button').forEach(button=>button.onclick=()=>jump(+button.dataset.frame));
variant.addEventListener('play',()=>{sync();master.play().catch(()=>{});});
variant.addEventListener('pause',()=>master.pause());
variant.addEventListener('seeked',sync);
variant.addEventListener('timeupdate',()=>{
  sync();
  if(qaEnd!==null && variant.currentTime>=qaEnd){
    qaEnd=null; variant.pause();
  }
});
change();
</script></html>
"""


def review_page(path: Path, master: Path, rows: list[dict]) -> None:
    def url(target: Path) -> str:
        return quote(relpath(target, path.parent), safe="/")

    items = []
    for row in rows:
        identity = escape(row["id"])
        title = escape(f"{row['id']} · {row['paint_zh']} / {row['light_zh']}")
        video, sheet = url(Path(row["delivery_file"])), url(Path(row["contact_sheet"]))
        items.append(f'<option value="{identity}" data-video="{video}" data-sheet="{sheet}">{title}</option>')
    times = "".join(f'<button type="button" data-frame="{index}">{index / FPS:.2f} s</button>' for index in SAMPLES)
    reports = {}
    for row in rows:
        if "quality" in row:
            value = row["quality"].copy()
            if "temporal_sheet" in value:
                value["temporal_sheet"] = url(Path(value["temporal_sheet"]))
            reports[row["id"]] = value
    data = json.dumps(reports, ensure_ascii=True).replace("<", "\\u003c")
    html = PAGE.replace("OPTIONS", "\n".join(items)).replace("MASTER", url(master)).replace("TIMES", times).replace("QADATA", data)
    temp = path.with_suffix(".part.html")
    temp.write_text(html)
    temp.replace(path)


def build(delivery: Path, orders: Path, out: Path, ids: list[str] | None, workers: int,
          quality: Path | None = None) -> None:
    ffmpeg = which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for same-frame contact sheets.")
    delivery = delivery.resolve()
    out = out.resolve()
    receipt_path = delivery / "delivery.json"
    receipt = json.loads(receipt_path.read_text())
    registry = json.loads(orders.read_text())
    if receipt["status"] != "complete":
        raise ValueError("Use a completed Hypit delivery, including for a selected subset.")
    recorded_master = receipt.get("original_master_sha256") or receipt["master"]["source_sha256"]
    if recorded_master != registry["master_sha256"]:
        raise ValueError("The Hypit delivery and the orders use different masters.")
    if "orders_sha256" in receipt and receipt["orders_sha256"] != digest(orders):
        raise ValueError("The order ledger no longer matches the Hypit receipt.")
    available = {row["id"]: row for row in receipt["variants"]}
    if len(available) != len(receipt["variants"]) or len(available) != receipt["variant_count"]:
        raise ValueError("The Hypit delivery has inconsistent variant counts.")
    selected = set(available) if ids is None else set(ids)
    choices = [row for row in registry["orders"] if row["id"] in selected and row["id"] in available]
    missing = sorted(selected - {row["id"] for row in choices})
    if not choices or missing:
        raise ValueError(f"Some review orders lack a matching completed delivery: {missing}")
    receipt_sha, orders_sha = digest(receipt_path), digest(orders)
    quality_sha, alerts, extra_frames = None, {}, {}
    if quality is not None:
        quality_report = json.loads(quality.read_text())
        if quality_report["hypit_receipt_sha256"] != receipt_sha or quality_report["orders_sha256"] != orders_sha:
            raise ValueError("The QA report does not refer to this Hypit delivery and order registry.")
        quality_sha = digest(quality)
        for order in choices:
            key = order["id"]
            result = quality_report["variants"].get(key)
            if result is None or result["order"] != order:
                raise ValueError(f"QA results for delivery {key} are missing or refer to another order.")
            file_sha = result.get("media", {}).get("file_sha256")
            if file_sha is not None and file_sha != available[key]["file_sha256"]:
                raise ValueError(f"QA report for {key} refers to another file.")
            alerts[key] = review_alerts(result)
            windows = alerts[key]["temporal_windows"]
            extra_frames[key] = {frame for window in windows for frame in window["frames"]}
    out.mkdir(parents=True, exist_ok=True)
    sheets = out / "sheets"
    sheets.mkdir(exist_ok=True)
    master_file, master_sha = artifact(delivery, receipt["master"])
    crops = track_crops(recorded_master)
    master_indices = set(SAMPLES).union(*extra_frames.values())
    master_samples = images(ffmpeg, master_file, tuple(sorted(master_indices)))

    def inspect(order: dict) -> dict:
        key = order["id"]
        delivered, sha = artifact(delivery, available[key])
        sheet = sheets / f"{key}.jpg"
        indices = tuple(sorted(set(SAMPLES) | extra_frames.get(key, set())))
        candidate = images(ffmpeg, delivered, indices)
        contact_sheet(sheet, order, master_samples, candidate, crops)
        data = order | {"delivery_file": str(delivered), "delivery_file_sha256": sha,
                        "contact_sheet": str(sheet), "contact_sheet_sha256": digest(sheet),
                        "visual_status": "pending", "complete_playback_reviewed": False}
        if key in alerts:
            data["quality"] = alerts[key]
            if extra_frames[key]:
                motion = sheets / f"{key}-temporal.jpg"
                temporal_sheet(motion, order, alerts[key]["temporal_windows"], master_samples, candidate, crops)
                data["quality"].update(temporal_sheet=str(motion), temporal_sheet_sha256=digest(motion))
        return data

    with ThreadPoolExecutor(max_workers=workers) as pool:
        reviewed = list(pool.map(inspect, choices))
    report = {"scope": "manual visual review materials",
              "master_file": str(master_file), "master_file_sha256": master_sha,
              "master_source_sha256": recorded_master, "hypit_receipt_sha256": receipt_sha,
              "order_registry_sha256": orders_sha, "frame_rate": FPS, "clip_frames": FRAME_COUNT,
              "sample_frames_zero_based": SAMPLES, "inspection_crops_by_sample": [crops[i] for i in SAMPLES],
              "criteria": ["full clip playback", "paint coverage and silver spill at panel edges",
                           "paint reflections and dark tone continuity", "glass, lamp and wheel detail",
                           "camera, movement and original scene consistency"],
              "candidate_count": len(reviewed), "orders": reviewed}
    if quality_sha is not None:
        report["quality_report_sha256"] = quality_sha
        report["maximum_temporal_windows_per_order"] = MAX_TEMPORAL_WINDOWS
    ledger = out / "visual-ledger.json"
    temporary = ledger.with_suffix(".part.json")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(ledger)
    review_page(out / "index.html", master_file, reviewed)
    print(f"{len(reviewed)} verified delivery files ready for visual inspection: {out / 'index.html'}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--delivery", type=Path, required=True)
    cli.add_argument("--orders", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--ids", type=str, nargs="+")
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    cli.add_argument("--quality", type=Path, help="Matching automatic quality report with frame alerts.")
    args = cli.parse_args()
    build(args.delivery, args.orders, args.out, args.ids, args.workers, args.quality)

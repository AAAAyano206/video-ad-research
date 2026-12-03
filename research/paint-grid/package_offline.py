#!/usr/bin/env python3
"""Pack the verified 100-order Hypit research batch for local browser review."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo


PACKAGE = "automotive-ad-paint-100-workbench"
IDS = [f"variant-{number:03}" for number in range(1, 101)]
OPEN = "打开工作台.html"
PRIVATE_TEXT = ("/Users/", "\\\\Users\\\\", "/.runtime/", "file://", "Bearer ", "ssh://", "modelarts.")


def digest(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path):
    return json.loads(path.read_bytes())


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


class ReviewLinks(HTMLParser):
    def __init__(self, text: str):
        super().__init__()
        self.orders = []
        self.master = None
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "video" and fields.get("id") == "master":
            self.master = fields.get("src")
        if tag == "option" and "data-video" in fields:
            self.orders.append(tuple(fields[key] for key in ("value", "data-video", "data-sheet")))
        for key in ("src", "href", "data-video", "data-sheet"):
            uri = fields.get(key) or ""
            require(":" not in uri and not uri.startswith("/"), f"Offline page contains a nonlocal asset: {uri}")


def web_page(title: str, content: str) -> str:
    return f'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
body{{margin:1rem auto;padding:0 1rem;max-width:75rem;background:#edf2f5;color:#122a3d;font:16px/1.6 system-ui,sans-serif}}
a{{color:#155172}} img{{display:block;max-width:100%;height:auto}} figure{{margin:2rem 0}} figcaption{{margin-bottom:.5rem}}
</style>
{content}
</html>
'''


def package_inputs(run: Path) -> tuple[dict, dict]:
    delivery_path = run / "delivery/delivery.json"
    quality_path = run / "quality.json"
    delivery, quality = read(delivery_path), read(quality_path)
    research, visual = read(run / "quality-color-stress.json"), read(run / "visual/visual-ledger.json")
    delivery_hash = digest(delivery_path)
    order_hash = digest(run / "orders.json")
    rows = delivery["variants"]
    sheets = visual["orders"]
    clock = {"width": 576, "height": 384, "fps": 24, "frames": 144, "duration_s": 6.0}
    require(delivery["status"] == "complete" and delivery["video"] == clock
            and delivery["variant_count"] == len(rows) == len(sheets) == 100
            and delivery["hypit_external_provider_requests"] == delivery["text_to_video_calls"] == 0
            and delivery["audio"]["pcm_identical_to_source"] is True
            and [row["id"] for row in rows] == [row["id"] for row in sheets] == IDS
            and quality["hypit_receipt_sha256"] == research["hypit_receipt_sha256"]
            == visual["hypit_receipt_sha256"] == delivery_hash
            and quality["orders_sha256"] == research["orders_sha256"] == visual["order_registry_sha256"] == order_hash
            and visual["quality_report_sha256"] == digest(quality_path)
            and quality["automatic_pass_count"] == 100 and quality["automatic_full_grid_pass"] is True
            and research["requested_variant_count"] == 100 and research["automatic_pass_count"] == 75
            and quality["review_required"] is True,
            "The final delivery and its primary, stress and visual evidence must all match.")
    files = {}
    master = delivery["master"]
    require(master["file"] == "master.mp4" and master["file_sha256"] == visual["master_file_sha256"]
            == quality["delivered_master"]["media"]["file_sha256"], "Mismatched master video.")
    files["delivery/master.mp4"] = (run / "delivery/master.mp4", master["file_sha256"])
    public_orders = []
    for row, sheet in zip(rows, sheets, strict=True):
        key = row["id"]
        clip = f"variants/{key}.mp4"
        image = f"visual/sheets/{key}.jpg"
        actual = quality["variants"][key]
        auxiliary = research["variants"][key]
        require(row["file"] == clip and sheet["delivery_file_sha256"] == row["file_sha256"]
                == actual["media"]["file_sha256"] == auxiliary["media"]["file_sha256"]
                and actual["automatic_screen_pass"] is True, f"{key}: mismatched audited video.")
        files[f"delivery/{clip}"] = (run / "delivery" / clip, row["file_sha256"])
        files[image] = (run / image, sheet["contact_sheet_sha256"])
        public_orders.append({
            "id": key, "paint": sheet["paint_zh"], "lighting": sheet["light_zh"],
            "video": f"delivery/{clip}", "comparison_sheet": image, "primary_screen_pass": True,
            "directional_color_stress_screen_pass": auxiliary["automatic_screen_pass"],
        })
    manifest = {
        "format": "paint-grid-offline-review@1", "scope": "single-master paint and lighting research demonstration",
        "master": "delivery/master.mp4", "orders": public_orders, "video": clock,
        "primary_automatic_screen_passed": 100, "directional_color_stress_screen_passed": 75,
        "commercial_signoff": "pending", "sample_frames_zero_based": visual["sample_frames_zero_based"],
        "original_sound": {"decoded_pcm_sha256": delivery["audio"]["source_decoded_pcm_sha256"],
                           "verification_sample_rate": delivery["audio"]["verification_pcm_sample_rate"]},
    }
    return manifest, files


def presentation(run: Path) -> tuple[dict[str, bytes], dict[str, tuple[Path, str]]]:
    workbench_path = run / "visual/index.html"
    workbench = workbench_path.read_text()
    links = ReviewLinks(workbench)
    require(links.master == "../delivery/master.mp4" and links.orders == [
        (key, f"../delivery/variants/{key}.mp4", f"sheets/{key}.jpg") for key in IDS
    ], "Workstation must use the actual 100 relative video and review-sheet paths.")
    header = "<h1>同母版变体审片</h1>"
    require(workbench.count(header) == 1, "Could not identify the offline workbench heading.")
    workbench = workbench.replace(header, '''<h1>同母版汽车广告 · 100 条变体</h1>
<p><strong>主技术筛查 100/100 通过</strong>。同一条母版，10 种车色 × 10 种光照。影片保留原母版声音。</p>
<p><a href="../stress-review/index.html">查看额外的方向色差压力检查（75/100）</a> · <a href="../manifest.json">查看文件校验清单</a></p>''')
    launcher = web_page("汽车广告离线工作台", '''<meta http-equiv="refresh" content="0; url=visual/index.html">
<p><a href="visual/index.html">打开 100 条同母版离线工作台</a></p>''')
    captions, review_files = [], {}
    events = read(run / "stress-review/events.json")
    require(len(events) == 30 and all(len(event) == 5 and event[0] in IDS for event in events),
            "Expected the 30 localized stress review windows.")
    for first in range(1, 31, 5):
        last = first + 4
        filename = f"events-{first:02}-{last:02}.jpg"
        relative = f"stress-review/{filename}"
        source = run / relative
        review_files[relative] = source, digest(source)
        captions.append(f'<figure><figcaption>抽查窗口 {first}–{last}</figcaption>'
                        f'<a href="{filename}"><img src="{filename}" alt="抽查窗口 {first} 到 {last} 的相邻帧放大图" loading="lazy"></a></figure>')
    stress_page = web_page("方向色差压力检查", '''<h1>方向色差压力检查</h1>
<p><a href="../visual/index.html">返回影片对照工作台</a></p>
<p><strong>额外压力检查 75/100 自动通过</strong>。余下 25 条留下局部帧标记。下图记录抽查的 30 个窗口，方便在原片中逐帧复核。</p>
<p>主技术筛查为 100/100。全批已有各时段的抽帧观察，商业投放前还需完整人工审片。</p>
''' + "\n".join(captions))
    readme = f'''# 同母版汽车广告离线工作台

请先完整解压，再用浏览器打开 **{OPEN}**。可以直接打开 `visual/index.html`。工作台使用本地文件，播放无需连接网络。

- 左边是银灰母版，右边是所选成片。点击「同步播放」看完整 6 秒，或点时间按钮比较同刻画面与放大图。
- 试播 `variant-015` 和 `variant-100`，在 5.58 秒检查门板、机盖、窗线与轮毂。100 条视频都可通过下拉框打开，原 MP4 位于 `delivery/variants/`。
- 这一轮验证 10 种车漆和 10 种光照，共 100 条 Hypit 成片，规格为 576 × 384、24 帧/秒，保留原母版声轨。主要技术筛查 100/100 通过。
- 可选的方向色差压力检查 75/100 通过，其余标记集中在局部帧。`stress-review/index.html` 附有 30 个抽查窗口。演示用样片仍需商业投放前完整人工审片。
- `manifest.json` 列出媒体、页面和同秒图片的字节数与 SHA-256。
'''
    texts = {OPEN: launcher, "README.md": readme, "visual/index.html": workbench,
             "stress-review/index.html": stress_page}
    for entry, value in texts.items():
        require(not any(marker.lower() in value.lower() for marker in PRIVATE_TEXT),
                f"Private path or service reference in {entry}.")
    return {entry: value.encode("utf-8") for entry, value in texts.items()}, review_files


def add_file(archive: ZipFile, root: str, relative: str, data: bytes | Path) -> None:
    info = ZipInfo(f"{root}/{relative}")
    info.external_attr = 0o100644 << 16
    info.compress_type = ZIP_DEFLATED if isinstance(data, bytes) else ZIP_STORED
    if isinstance(data, bytes):
        archive.writestr(info, data)
    else:
        with archive.open(info, "w") as out, data.open("rb") as source:
            shutil.copyfileobj(source, out)


def verify(path: Path, root: str, manifest: dict) -> None:
    rows = manifest["files"]
    names = {f"{root}/{relative}" for relative in rows} | {f"{root}/manifest.json"}
    with ZipFile(path) as archive:
        require(archive.testzip() is None and set(archive.namelist()) == names
                and len(archive.namelist()) == len(names), "Corrupt or unexpected archive member.")
        require(json.loads(archive.read(f"{root}/manifest.json")) == manifest, "Archive manifest changed.")
        for relative, row in rows.items():
            entry = f"{root}/{relative}"
            info = archive.getinfo(entry)
            with archive.open(info) as stream:
                require(info.file_size == row["bytes"] and hashlib.file_digest(stream, "sha256").hexdigest() == row["sha256"],
                        f"Archive member does not match the primary file: {relative}")


def package(run: Path, out: Path) -> None:
    require(out.suffix == ".zip" and not out.exists(), f"Choose a fresh ZIP destination: {out}")
    manifest, primary = package_inputs(run)
    documents, stress = presentation(run)
    media = primary | stress
    root = out.stem
    publication = {}
    for relative, (source, expected) in media.items():
        require(digest(source) == expected, f"Input bytes no longer match the research evidence: {relative}")
        publication[relative] = {"bytes": source.stat().st_size, "sha256": expected}
    for relative, source in documents.items():
        publication[relative] = {"bytes": len(source), "sha256": hashlib.sha256(source).hexdigest()}
    manifest["files"] = publication
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".offline-workbench-", dir=out.parent) as folder:
        pending = Path(folder) / "verified.zip"
        with ZipFile(pending, "w") as archive:
            for relative, source in sorted({**documents, **{key: value[0] for key, value in media.items()},
                                            "manifest.json": manifest_bytes}.items()):
                parts = PurePosixPath(relative).parts
                require(not any(part in {"", ".", "..", "/"} for part in parts), f"Invalid ZIP path: {relative}")
                add_file(archive, root, relative, source)
        verify(pending, root, manifest)
        require(not out.exists(), f"Another process created the destination: {out}")
        pending.rename(out)
    print(f"{out}: {out.stat().st_size} bytes, SHA-256 {digest(out)}, {len(publication)} verified members under {root}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=Path(f"{PACKAGE}.zip"))
    args = cli.parse_args()
    package(args.run.resolve(), args.out.resolve())

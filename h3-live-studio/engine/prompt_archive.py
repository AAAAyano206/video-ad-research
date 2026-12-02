"""Write a portable batch, including a completely offline player."""

import json
import os
from html import escape
from zipfile import ZIP_STORED, ZipFile

from .modelarts import save


def package(work, manifest):
    story_batch = manifest.get("version") == 2
    options = []
    notes = []
    for index, variant in enumerate(manifest["variants"]):
        options.append(
            f'<option value="{index}">{index + 1:02d}　{escape(variant["title"])}</option>'
        )
        notes.append(
            {
                "file": variant["file"],
                "seconds": variant["seconds"],
                "title": variant["title"],
                "ranges": "，".join(f"{a}–{b} 秒" for a, b in variant["source_ranges"]),
            }
        )
    data = json.dumps(notes, ensure_ascii=False).replace("<", r"\u003c")
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>汽车广告母版与订单成片</title>
<style>body{color:#19393c;background:#f5f6f1;font:17px/1.6 system-ui,sans-serif;margin:0 auto;max-width:1120px;padding:32px 20px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:24px}h1{font-size:2rem}h2{font-size:1.15rem;font-weight:650}video{width:100%;height:320px;object-fit:contain;background:#102529;border-radius:5px}select{font:inherit;color:inherit;padding:5px;max-width:100%}a{color:#135f57}summary{cursor:pointer}</style>
<h1>母版与派生成片</h1><p>__SUMMARY__</p>
<main><section><h2>母版 · 15 秒</h2><video id="master" controls preload="metadata" src="master.mp4"></video>
<details><summary>生成提示词</summary><p>__PROMPT__</p></details></section>
<section><h2><label for="edition">选择派生片</label></h2><select id="edition">__OPTIONS__</select>
<video id="player" controls preload="metadata"></video><p id="detail"></p><button type="button" id="sync">同步到母版当前秒</button></section></main>
<p><a href="manifest.json">逐单技术回执</a>　<a href="master-receipt.json">原 H3 作业回执</a></p>
__CREDITS__
<script>const master=document.getElementById("master");const rows=__ROWS__,select=document.getElementById('edition'),player=document.getElementById('player');function update(){const row=rows[Number(select.value)];player.src=row.file;document.getElementById('detail').textContent=row.title+'，'+row.seconds+' 秒，母版区间 '+row.ranges;}select.addEventListener('change',update);document.getElementById('sync').onclick=()=>{player.currentTime=Math.min(master.currentTime,player.duration||0)};update();</script></html>"""
    summary = (
        f"一条 H3 母版，{manifest['count']} 个画面变体。车型、车漆、环境由本机 3D 重新渲染，共用停车绕拍剧情、摄影机轨迹和原声。"
        if story_batch else
        f"历史包装对照。一条 H3 母版，{manifest['count']} 份按剪辑、画幅和投放文案制作的成片。"
    )
    credits = ""
    if manifest.get("render_look") in {"detail_glb_pbr_panorama", "studio_light_and_harbor_contact", "captured_studio_light"}:
        credits = (
            '<details><summary>车身与场景素材</summary><p>五种车身来自 vinish.dev 的 '
            '<a href="https://vinish.dev/free-3d-models/realistic-cars">Realistic Cars</a>、'
            '<a href="https://vinish.dev/free-3d-models/pickups-and-suvs">Pickups and SUVs</a>、'
            '<a href="https://vinish.dev/free-3d-models/classic-cars-1950s-1970s">Classic Cars</a>，'
            '按 <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a> 使用。'
            '本演示重新着色并统一车牌外观。灯光与背景参考来自 '
            '<a href="https://polyhaven.com/license">Poly Haven（CC0）</a>。</p></details>'
        )
    html = html.replace("__SUMMARY__", summary).replace("__CREDITS__", credits)
    # Substitute user-provided text last so it cannot introduce another placeholder substitution.
    html = html.replace("__COUNT__", str(manifest["count"])).replace(
        "__OPTIONS__", "".join(options)
    )
    html = html.replace("__ROWS__", data).replace(
        "__PROMPT__", escape(manifest["prompt"])
    )
    save(work / "index.html", html.encode())
    temp = work / "batch.part.zip"
    with ZipFile(temp, "w", ZIP_STORED) as pack:
        for name in [
            "master.mp4",
            "master-receipt.json",
            "manifest.json",
            "index.html",
            *(v["file"] for v in manifest["variants"]),
        ]:
            pack.write(work / name, name)
    target = work / "batch.zip"
    os.replace(temp, target)
    return target

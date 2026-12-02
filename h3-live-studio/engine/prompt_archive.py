"""Write a portable batch, including a completely offline player."""

import json
import os
from html import escape
from zipfile import ZIP_STORED, ZipFile

from .modelarts import save


def package(work, manifest):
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
                "ranges": "，".join(f"{a}–{b} 秒" for a, b in variant["source_ranges"]),
            }
        )
    data = json.dumps(notes, ensure_ascii=False).replace("<", r"\u003c")
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>汽车广告母版与订单成片</title>
<style>body{color:#19393c;background:#f5f6f1;font:17px/1.6 system-ui,sans-serif;margin:0 auto;max-width:1120px;padding:32px 20px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:24px}h1{font-size:2rem}h2{font-size:1.15rem;font-weight:650}video{width:100%;height:320px;object-fit:contain;background:#102529;border-radius:5px}select{font:inherit;color:inherit;padding:5px;max-width:100%}a{color:#135f57}summary{cursor:pointer}</style>
<h1>母版与订单成片</h1><p>一个 H3 母版，__COUNT__ 份实际派生视频。每条均保持母版选定时段的画面与原声，业务验收单列。</p>
<main><section><h2>母版 · 15 秒</h2><video controls preload="metadata" src="master.mp4"></video>
<details><summary>生成提示词</summary><p>__PROMPT__</p></details></section>
<section><h2><label for="edition">选择订单</label></h2><select id="edition">__OPTIONS__</select>
<video id="player" controls preload="metadata"></video><p id="detail"></p></section></main>
<p><a href="manifest.json">逐单技术回执</a>　<a href="master-receipt.json">原 H3 作业回执</a></p>
<script>const rows=__ROWS__,select=document.getElementById('edition'),player=document.getElementById('player');function update(){const row=rows[Number(select.value)];player.src=row.file;document.getElementById('detail').textContent=row.seconds+' 秒，母版区间 '+row.ranges;}select.addEventListener('change',update);update();</script></html>"""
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

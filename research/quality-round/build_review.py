"""Build the portable local video review page from the exact checked experiment catalog."""
from html import escape
import json
import os
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def relative(path):
    return escape(os.path.relpath(ROOT / path, HERE), quote=True)


def section(row):
    title = escape(row["title"])
    scope = escape(row["scope"])
    return f"""
<article class="test" id="{escape(row['id'])}">
<h2>{title}</h2><p>{scope}</p>
<div class="videos">
  <div><p>母版</p><video controls playsinline preload="metadata" src="{relative(row['master'])}"></video></div>
  <div><p>本轮派生</p><video controls playsinline preload="metadata" src="{relative(row['video'])}"></video></div>
</div>
<p class="transport"><button data-sync>同步播放</button>
<button data-time="0.5">0.50 秒</button><button data-time="3">3.00 秒</button>
<button data-time="5.58">5.58 秒</button></p>
<p><a href="{relative(row['receipt'])}">严格校验回执</a></p>
<details><summary>展开同秒对照图</summary>
  <a href="{relative(row['illustration'])}"><img loading="lazy" src="{relative(row['illustration'])}" alt="{title}的同秒画面对照"></a>
</details>
</article>"""


def main():
    rows = json.loads((HERE / "catalog.json").read_text(encoding="utf-8"))["directions"]
    navigation = " ".join(f"<a href=\"#{escape(row['id'])}\">{escape(row['title'])}</a>" for row in rows)
    articles = "\n".join(map(section, rows))
    output = f"""<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>汽车广告变体质量复验</title>
<style>
:root{{font:16px/1.6 system-ui,sans-serif;color:#182f3a;background:#edf3f4}}
body{{margin:0}}
main{{max-width:1100px;margin:auto;padding:3rem 1.2rem}}
h1{{font-size:clamp(2rem,5vw,3.5rem);line-height:1.15;margin:0 0 1rem}}
nav{{display:flex;flex-wrap:wrap;gap:.65rem 1rem;margin-block:1.6rem}}
a{{color:#11605e;text-underline-offset:.23em}}
.test{{margin:1.2rem 0;background:white;padding:1.3rem 1.5rem;border-radius:1rem;border:1px solid #d3e1e1}}
.test h2{{margin:0}} .test p{{margin:.6rem 0}}
.videos{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.85rem}}
video{{display:block;width:100%;aspect-ratio:3/2;background:#0c1b22;border-radius:.55rem}}
button{{font:inherit;background:#145f5a;color:white;border:none;border-radius:.55rem;padding:.34rem .8rem;cursor:pointer}}
.transport{{display:flex;flex-wrap:wrap;gap:.5rem}}
[data-time]{{background:#e5f0ee;color:#145f5a}}
summary{{color:#11605e;cursor:pointer}}
details img{{display:block;max-width:100%;max-height:750px;margin:1rem auto}}
@media(max-width:550px){{main{{padding:2rem .75rem}}.test{{padding:.85rem}}.videos{{grid-template-columns:1fr}}}}
</style></head>
<body><main><h1>汽车广告变体质量复验</h1>
<p>九个方向的代表样片。车漆本批 100/100，其他方向以本页标注范围的成片为准。</p>
<p><a href="{relative('automotive-ad-offline-demo/index.html')}">打开百条离线工作台</a> ·
<a href="{relative('research/report-archive/automotive-ad-technical-validation-report.docx')}">技术验证报告</a> <a href="{relative('automotive-ad-research-and-validation.docx')}">研究论文</a></p>
<nav aria-label="方向">{navigation}</nav>
{articles}</main>
<script>
document.querySelectorAll('article').forEach(article => {{
  const [master, variant] = article.querySelectorAll('video');
  const clips = [master, variant];
  const button = article.querySelector('[data-sync]');
  variant.muted = true;
  article.querySelectorAll('[data-time]').forEach(jump => {{
    jump.addEventListener('click', () => {{
      clips.forEach(clip => {{ clip.pause(); clip.currentTime = Number(jump.dataset.time); }});
    }});
  }});
  button.addEventListener('click', async () => {{
    if (master.ended) master.currentTime = 0;
    variant.currentTime = master.currentTime;
    try {{ await Promise.all(clips.map(clip => clip.play())); }}
    catch {{ clips.forEach(clip => clip.pause()); }}
  }});
}});
</script></body></html>
"""
    (HERE / "index.html").write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()

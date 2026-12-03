"""Independently verify the published review pairs and build an offline HTML page."""
from __future__ import annotations

import argparse
from fractions import Fraction
from hashlib import file_digest, sha256
from html import escape
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def local_asset(path):
    result = (ROOT / path).resolve()
    if not result.is_relative_to(ROOT) or not result.is_file():
        raise ValueError(f"Missing repository asset: {path}")
    return result


def value(record, route):
    for field in route:
        record = record[field]
    return record


def hash_path(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def pcm_digest(path):
    result = subprocess.check_output(
        ["ffmpeg","-nostdin","-v","error","-i",path,"-map","0:a:0",
         "-ar","48000","-ac","2","-c:a","pcm_s16le","-f","s16le","-"], timeout=45)
    if not result:
        raise ValueError(f"Missing decoded PCM samples: {path.name}")
    return sha256(result).hexdigest()


def media_header(path):
    raw = subprocess.check_output(
        ["ffprobe","-v","error","-count_frames","-select_streams","v:0",
         "-show_entries","stream=width,height,r_frame_rate,nb_read_frames,duration", "-of","json", path], timeout=45)
    stream, = json.loads(raw)["streams"]
    return {"frames":int(stream["nb_read_frames"]), "fps":str(Fraction(stream["r_frame_rate"])),
            "width":int(stream["width"]), "height":int(stream["height"]), "seconds":float(stream["duration"])}


def verify(row):
    product = local_asset(row["video"])
    receipt = local_asset(row["receipt"])
    payload = json.loads(receipt.read_bytes())
    actual = hash_path(product)
    if value(payload,row["video_sha_field"]) != actual:
        raise ValueError(f"{row['id']}: MP4 differs from the measured receipt")
    for gate in row["gates"]:
        if value(payload,gate["field"]) is not gate["expected"]:
            raise ValueError(f"{row['id']}: unexpected disposition at {gate['field']}")
    for table in row.get("gate_tables",[]):
        detail = list(value(payload,table["field"]).values())
        if (len(detail) != table["count"] or any(type(bit) is not bool for bit in detail)
                or sum(detail) != table["passes"]):
            raise ValueError(f"{row['id']}: inconsistent individual decisions at {table['field']}")
    for rule in row.get("rule_files",[]):
        documented = local_asset(rule["asset"])
        expected = value(payload,rule["field"])
        actual_rule = json.loads(documented.read_bytes()) if rule.get("compare_json") else hash_path(documented)
        if actual_rule != expected:
            raise ValueError(f"{row['id']}: the recorded rule differs from {rule['asset']}")
    master = local_asset(row["master"])
    master_hash = hash_path(master)
    if master_hash != value(payload,row["master_sha_field"]):
        raise ValueError(f"{row['id']}: the displayed master differs from the evidence")
    expected_header = media_header(master)
    actual_header = media_header(product)
    if actual_header != expected_header:
        raise ValueError(f"{row['id']}: video clock or picture dimensions differ from the displayed master")
    pcm = pcm_digest(master)
    if pcm != pcm_digest(product):
        raise ValueError(f"{row['id']}: original sounds differ at the decoded sample level")
    comparison = None
    if row.get("comparison"):
        comparison = local_asset(row["comparison"])
        if hash_path(comparison) != value(payload,row["comparison_sha_field"]):
            raise ValueError(f"{row['id']}: the displayed comparison differs from the evidence")
        if media_header(comparison) != expected_header or pcm_digest(comparison) != pcm:
            raise ValueError(f"{row['id']}: the comparison clock or decoded PCM differs from the master")
    if row.get("illustration"):
        local_asset(row["illustration"])
    return {**actual_header,"id":row["id"],"sha256":actual,"master_sha256":master_hash,
            "comparison_sha256":hash_path(comparison) if comparison else None,
            "pcm_sha256":pcm,"receipt_sha256":hash_path(receipt),
            "scope":row["scope"],"display_status":row["status"]}


def href(asset):
    return escape(os.path.relpath(ROOT/asset,HERE),quote=True)


def movie(label,path):
    return f'<figure><figcaption>{label}</figcaption><video controls playsinline preload="metadata" src="{href(path)}"></video></figure>'


def card(row):
    clips = [movie("母版",row["master"])]
    if row.get("comparison"):
        clips.append(movie("对照",row["comparison"]))
    clips.append(movie("本轮实际输出",row["video"]))
    illustration = (f'<details><summary>展开同秒图</summary><a href="{href(row["illustration"])}">'
                    f'<img alt="{escape(row["title"])}的同秒画面" src="{href(row["illustration"])}" loading="lazy"></a></details>') if row.get("illustration") else ""
    return f'''<article id="{escape(row['id'])}">
<h2>{escape(row["title"])}</h2><p class="status">{escape(row["status"])}</p>
<p>{escape(row["scope"])}</p><div class="films">{"".join(clips)}</div>
<div class="buttons"><button data-play>同步播放</button><button data-time="0.5">0.50 秒</button>
<button data-time="3">3.00 秒</button><button data-time="5.58">5.58 秒</button>
<a href="{href(row['receipt'])}">技术回执</a></div>{illustration}</article>'''


def render(rows):
    navigation = " ".join(f'<a href="#{row["id"]}">{escape(row["title"])}</a>' for row in rows)
    sections = "\n".join(map(card,rows))
    return f'''<!doctype html><html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>跨母版与同单组合验证</title><style>
:root {{ font:16px/1.55 system-ui,sans-serif;background:#eaf1f0;color:#172f37; }}
body {{ margin:0; }} main {{ width:min(1160px,calc(100% - 2rem));margin:2.5rem auto; }}
h1 {{ font-size:clamp(2rem,5vw,3.3rem);line-height:1.15;margin:0 0 .9rem; }}
h2,p {{ margin:.55rem 0; }} a {{ color:#176961;text-underline-offset:.2em; }}
nav,.buttons {{ display:flex;flex-wrap:wrap;align-items:center;gap:.65rem 1rem; }}
nav {{ margin:1.2rem 0; }} article {{ margin:1.35rem 0;padding:1.25rem 1.5rem;border-radius:13px;background:white;border:1px solid #ccddda; }}
.status {{ color:#27665f;font-weight:650; }} .films {{ display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr));gap:.8rem; }}
figure {{ margin:0; }} figcaption {{ margin:.75rem 0 .3rem; }}
video {{ width:100%;aspect-ratio:3/2;display:block;background:#0c1b20;border-radius:8px;object-fit:contain; }}
.buttons {{ margin:1rem 0; }} button {{ font:inherit;border:0;border-radius:7px;background:#e4f0ed;color:#15453e;padding:.35rem .7rem;cursor:pointer; }}
button[data-play] {{ background:#165f56;color:white; }} summary {{ cursor:pointer;color:#176961; }}
img {{ max-width:100%;max-height:780px;display:block;margin:.6rem auto; }}
</style></head><body><main>
<h1>跨母版与同单组合验证</h1>
<p>查看实际输出、旧对照与失败条件。每组回执登记原片、阈值和验收范围。</p>
<p><a href="../quality-round/index.html">上轮九项复验</a> · <a href="README.md">研究索引</a> · <a href="verified.json">独立媒体核验</a></p>
<nav aria-label="各试验">{navigation}</nav>
{sections}
</main><script>
document.querySelectorAll('article').forEach(article => {{
  const videos = [...article.querySelectorAll('video')];
  const master = videos[0];
  videos.slice(1).forEach(clip => {{ clip.muted = true; }});
  article.querySelectorAll('[data-time]').forEach(button => button.addEventListener('click', () => {{
    videos.forEach(clip => {{ clip.pause(); clip.currentTime = Math.min(Number(button.dataset.time), clip.duration || 0); }});
  }}));
  article.querySelector('[data-play]').addEventListener('click', async () => {{
    document.querySelectorAll('video').forEach(clip => {{ if (!videos.includes(clip)) clip.pause(); }});
    if (master.ended) master.currentTime = 0;
    videos.slice(1).forEach(clip => {{ clip.currentTime = master.currentTime; }});
    try {{ await Promise.all(videos.map(clip => clip.play())); }}
    catch {{ videos.forEach(clip => clip.pause()); }}
  }});
}});
</script></body></html>
'''


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--verify-only", action="store_true")
    settings = args.parse_args()
    rows = json.loads((HERE/"catalog.json").read_text())["trials"]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("The review catalog requires unique, nonempty rows")
    audits = [verify(row) for row in rows]
    if not settings.verify_only:
        (HERE/"verified.json").write_text(json.dumps({"trials":audits},ensure_ascii=False,indent=2)+"\n")
        (HERE/"index.html").write_text(render(rows))
    print(f"Independent file SHA, receipt, video clocks and exact PCM matched for {len(audits)} trial pairs.")


if __name__ == "__main__":
    main()

"""Collect verified fresh100 lineage and package an offline review workbench."""

from __future__ import annotations

import argparse
from collections import Counter
import html
import json
from pathlib import Path
import shutil
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

from edit_batch import MASTER_SHA256, digest, dump, order_rows

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text())


def verify_inputs(work):
    basis = load(work / "basis.json")
    orders = load(work / "orders.json")
    comparison_hashes = {
        digest(path) for path in (work / "sources").glob("direct-*.mp4")
    }
    if len(comparison_hashes) != 3 or orders["master_sha256"] != MASTER_SHA256:
        raise ValueError("Expected one new frozen master and three independent comparisons")
    if any(item["reference_sha256"] in comparison_hashes for item in basis.values()):
        raise ValueError("A direct comparison was used as an encode input")
    if orders["comparison_as_donor"] or orders["previous_batch_as_donor"]:
        raise ValueError("This order ledger contains excluded input sources")
    return basis, orders, comparison_hashes


def collect(work):
    basis, d, comparisons = verify_inputs(work)
    rows = d["orders"]
    if rows != order_rows():
        raise ValueError("Unexpected or incomplete order ledger")
    paths = work / "decoded"
    records = []
    for item in rows:
        vid = item["id"]
        stage = work / "variant-work" / vid / "full"
        ledger = load(stage / "lineage.json")
        receipt = ledger["vae_decode"]
        if ledger["task"] != item or digest(paths / f"{vid}.mp4") != receipt["output_sha256"]:
            raise ValueError(f"Decode file not bound to the exact order: {vid}")
        if ledger["variant_latent_sha256"] != receipt["input_sha256"]:
            raise ValueError(f"VAE latent hash mismatch: {vid}")
        nodes = [m["class_type"] for m in receipt["graph"].values()]
        if nodes != ["VAELoader", "LoadLatent", "VAEDecode", "ImageFromBatch", "CreateVideo", "SaveVideo"]:
            raise ValueError(f"Unexpected decoder workflow: {nodes}")
        records.append(ledger)
    if len({r["variant_latent_sha256"] for r in records}) != len(rows):
        raise ValueError("Duplicate latent outputs")
    if len({r["vae_decode"]["output_sha256"] for r in records}) != len(rows):
        raise ValueError("Duplicate VAE clips")
    if any(r["vae_decode"]["output_sha256"] in comparisons for r in records):
        raise ValueError("Comparison hash found in the variants")
    effects = [r["weight_intervention"] for r in records]
    times = [r["vae_decode"]["seconds"] for r in records]
    encode_seconds = [r["receipt"]["seconds"] for r in basis.values()]
    evidence = {
        "scope": "10 paint treatments × 10 lighting looks; the same car, personnel, coastline, motion and sound",
        "prototype": d["master_sha256"], "input_sources": "only frozen fresh master and deterministic RGB guides derived from it",
        "independent_eval_comparisons": 3, "basis_vae_encodes": len(basis),
        "order_vae_decodes": len(records), "pilot_ablation_decodes": 8, "order_new_text_tokens": 0,
        "order_denoiser_calls": 0, "unique_latents": len(records), "unique_vae_video_files": len(records),
        "sum_basis_encode_s": round(sum(encode_seconds), 3),
        "sum_order_decode_s": round(sum(times), 3), "median_order_decode_s": round(median(times), 3),
        "weight_rank_counts": Counter(e["rank"] for e in effects),
        "weight_equivalent_activation_abs_max": max(e["equivalence_abs_max"] for e in effects),
        "weight_guard_rmse_before_median": median(e["guard_activation_rmse_before"] for e in effects),
        "weight_guard_rmse_after_median": median(e["guard_activation_rmse_after"] for e in effects),
        "orders": records,
    }
    return evidence


def write_page(out, records):
    observations = load(out / "quality.json")["manual_observations"]
    orders = [item["task"] | {"sample_review_status": observations[item["task"]["id"]]["status"]}
              for item in records]
    data = json.dumps(orders, ensure_ascii=False).replace("</", "<\\/")
    template = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>新母版 · 潜空间 100 条候选</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#132027;color:#e7f0f0;font:16px/1.5 system-ui,sans-serif}
main{max-width:1200px;margin:auto;padding:26px}h1{font-size:clamp(25px,4vw,38px);margin:0}.lead{color:#b6c8c9;max-width:740px}
nav{display:flex;gap:16px;flex-wrap:wrap}a{color:#a4e7d7}.view{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin:21px 0}
video{display:block;width:100%;aspect-ratio:3/2;background:#081014;border-radius:9px}h2{font-size:16px;margin:0 0 8px}
.panel{display:flex;gap:10px;align-items:center;flex-wrap:wrap}select,button{background:#20343c;color:#eff5f4;border:1px solid #57787b;border-radius:5px;padding:8px 11px;font:inherit}
#status{color:#a9c6c8}button:hover{background:#2e4b52}@media(max-width:680px){main{padding:14px}.view{grid-template-columns:1fr}}
</style>
<main><h1>同一条母版的 100 个潜空间候选</h1>
<p class="lead">一条海岸停车镜头，10 种车漆处理 × 10 种光照风格。保留车型、运镜和原声。</p>
<nav><a href="lineage.json">生成回执</a><a href="quality.json">画面筛查</a><a href="delivery.json">Hypit 交付回执</a></nav>
<p class="lead">独立 H3 对照仅用于审片。<a href="direct-comparison/direct-red.mp4">红</a> / <a href="direct-comparison/direct-blue.mp4">蓝</a> / <a href="direct-comparison/direct-green.mp4">绿</a></p>
__RETAKES__<section class="view"><div><h2>新 H3 母版</h2><video id="master" src="master.mp4" playsinline controls preload="metadata"></video></div>
<div><h2 id="label">潜空间候选</h2><video id="variant" playsinline controls preload="metadata" muted></video></div></section>
<section class="panel"><label>车漆 <select id="paint"></select></label><label>光照 <select id="light"></select></label><button id="sync">一起播放</button><a id="save" download>下载当前候选</a></section>
<p id="status" aria-live="polite"></p></main>
<script>
const orders=__DATA__;
const left=document.querySelector('#master'),right=document.querySelector('#variant'),paint=document.querySelector('#paint'),light=document.querySelector('#light');
function opts(control,key,label){const values=new Map(orders.map(r=>[r[key],r[label]]));for(const [id,text] of values) control.add(new Option(text,id));}
opts(paint,'paint_id','paint_zh');opts(light,'light_id','light_zh');
function select(){const row=orders.find(r=>r.paint_id===paint.value&&r.light_id===light.value);if(!row)return;
const t=left.currentTime;right.src='variants/'+row.id+'.mp4';right.onloadedmetadata=()=>{right.currentTime=Math.min(t,right.duration);};
document.querySelector('#label').textContent=row.paint_zh+' · '+row.light_zh;const a=document.querySelector('#save');a.href=right.src;
document.querySelector('#status').textContent=row.id+' · 6 秒 · '+(row.sample_review_status==='needs_revision'?'抽帧发现需返工':'抽帧不足以确认色板');
}paint.addEventListener('change',select);light.addEventListener('change',select);select();
document.querySelector('#sync').onclick=()=>{right.currentTime=left.currentTime;Promise.allSettled([left.play(),right.play()]);};
left.addEventListener('seeking',()=>{if(right.readyState>=1)right.currentTime=left.currentTime;});
left.addEventListener('pause',()=>right.pause());
</script></html>"""
    retakes = ""
    if (out / "material-retakes/albedo-red.mp4").is_file():
        retakes = ('<p class="lead">分离高光的三条返工预览。<a href="material-retakes/albedo-red.mp4">红</a>'
                   ' / <a href="material-retakes/albedo-blue.mp4">蓝</a>'
                   ' / <a href="material-retakes/albedo-green.mp4">绿</a></p>')
    (out / "index.html").write_text(template.replace("__DATA__", data).replace("__RETAKES__", retakes))


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("work", type=Path)
    args.add_argument("output", type=Path)
    args.add_argument("--quality", required=True, type=Path)
    p = args.parse_args()
    work, out = p.work.resolve(), p.output.resolve()
    delivery = work / "delivery"
    evidence = collect(work)
    for name in ("master.mp4", "delivery.json"):
        assert (delivery / name).is_file()
    if any(not (delivery/"variants"/f"{r['task']['id']}.mp4").is_file() for r in evidence["orders"]):
        raise ValueError("Hypit delivery is incomplete")
    out.mkdir(parents=True, exist_ok=True)
    (out / "variants").mkdir(exist_ok=True)
    for entry in (delivery / "variants").glob("variant-*.mp4"):
        shutil.copy2(entry, out / "variants" / entry.name)
    for name in ("master.mp4", "delivery.json"):
        shutil.copy2(delivery / name, out / name)
    comparisons = out / "direct-comparison"
    comparisons.mkdir(exist_ok=True)
    for entry in (work / "sources").glob("direct-*.mp4"):
        shutil.copy2(entry, comparisons / entry.name)
    retakes = work / "material-retakes/delivery"
    if (retakes / "delivery.json").is_file():
        rerender = load(retakes / "delivery.json")
        if rerender["variant_count"] != 3 or not rerender["audio"]["pcm_identical_to_source"]:
            raise ValueError("Invalid color material retakes")
        retake_out = out / "material-retakes"
        retake_out.mkdir(exist_ok=True)
        for color, item in zip(("red", "blue", "green"), rerender["variants"], strict=True):
            media = retakes / item["file"]
            if digest(media) != item["file_sha256"]:
                raise ValueError("Invalid color retake media hash")
            shutil.copy2(media, retake_out / f"albedo-{color}.mp4")
        shutil.copy2(retakes / "delivery.json", retake_out / "delivery.json")
    shutil.copy2(p.quality, out / "quality.json")
    dump(out / "lineage.json", evidence)
    write_page(out, evidence["orders"])
    zip_path = out.with_suffix(".zip")
    with ZipFile(zip_path, "w", ZIP_DEFLATED, compresslevel=2) as pack:
        for item in sorted(out.rglob("*")):
            if item.is_file():
                pack.write(item, item.relative_to(out))
    with ZipFile(zip_path) as pack:
        if pack.testzip() is not None or sum(n.startswith("variants/") for n in pack.namelist()) != 100:
            raise ValueError("Offline packet failed verification")
    print(json.dumps({k: v for k, v in evidence.items() if k != "orders"}, ensure_ascii=False))
    print(out, zip_path)


if __name__ == "__main__":
    main()

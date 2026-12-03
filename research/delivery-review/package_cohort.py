"""Build and independently verify a self-contained, read-only video review ZIP.

Generic input JSON has category, scope, limitations, expected_count, master,
and rows. Master and each row name path and receipt. Rows also name id, label,
technical_pass, evidence_sha256 and source, with optional group and note.
The source object can identify the reference, license, and official URL.
Relative inputs resolve from the JSON file. The output HTML needs no runtime.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.fresh100.delivery import layout, pcm, picture_frames, probe, sha

RUNTIME = ROOT / '.runtime/remaining-delivery'
OUTPUT = RUNTIME / 'review-packages'
ENVIRONMENT = RUNTIME / 'environment-audit/environment-cohort.json'
PANORAMA = ROOT / 'research/replacement-environment-library'
PROOF_KEYS = ('file_sha256', 'decoded_rgb_frames_sha256', 'decoded_pcm_sha256', 'decoded_frames',
              'hypit_build_id', 'hypit_picture_archive_sha256', 'changed_frames_vs_master')
SOURCE_KEYS = ('asset_id', 'label', 'asset_url', 'license_id', 'license_url', 'official_md5',
               'raw_sha256', 'authors', 'generator', 'license_note', 'reference_sha256')
SHA256 = re.compile(r'[a-f0-9]{64}')
SLUG = re.compile(r'[a-z0-9][a-z0-9_-]{0,79}')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def dump(document):
    return json.dumps(document, ensure_ascii=False, indent=2) + '\n'


def environment_group(label):
    for name, features in (
        ('水域与海岸', '港 湖 海 湾 河 岸 水 桥 渡 船 滩 码头'),
        ('城镇与建筑', '城 屋 街 镇 楼 库 建筑 广场 体育 赛道 赛车场'),
        ('山谷与旷野', '山 崖 岩 谷 坡 雪 荒 旷'),
        ('田野与林地', '田 草 林 野 园 地 丛 绿'),
    ):
        if any(word in label for word in features.split()):
            return name
    return '其他开阔背景'


def source_row(catalog, source):
    entry = catalog.get(source['asset_id'], {})
    return {**source, 'authors': entry.get('authors', {}), 'label': entry.get('name', 'Poly Haven 实景全景')}


def environment_spec(cohort_path):
    cohort = load(cohort_path)
    selected = cohort['selected']
    gate = cohort['pair_metric']['min_area']
    if (cohort['validated_research_cohort_clips'] != 100 or len(selected) != 100
            or cohort['missing_actual_throughput'] or cohort['verified_cohort_pairs'] != 4950
            or (cohort['minimum_selected_median_changed_area'] or 0) < gate):
        raise ValueError('The environment review requires the final, verified 100-film cohort.')

    views = {item['asset_id']: item['scene'] for name in ('bulk', 'supplement')
             for item in load(PANORAMA / f'panorama_{name}_recipes.json')}
    catalog = load(ROOT / '.runtime/replacement-environment-library/panoramas/raw/catalog.json')
    runs = {sha(path): path for path in (RUNTIME / 'environment-batches/npu-runs').glob('env-*/result.json')}
    pilot_summary = RUNTIME / 'pano-mountain/summary.json'
    pilot_sha = sha(pilot_summary)
    master, rows = None, []
    for item in selected:
        key = item['asset_id']
        signature = item['source_result_sha256']
        if signature == pilot_sha:
            pilot = load(pilot_summary)
            receipt_file = pilot_summary.parent / 'delivery/delivery.json'
            result = load(receipt_file)
            delivered = result['variant']
            if pilot['controls']['donor'] != item['original_site'] or not pilot.get('actual_hypit_delivery'):
                raise ValueError(f'Uncertified pilot result for {key}.')
            directory = receipt_file.parent
        else:
            receipt_file = runs[signature]
            result = load(receipt_file)
            if (result['status'] != 'complete' or result['new_text_to_video_calls'] != 0
                    or result['production_processes_unchanged'] is not True):
                raise ValueError(f'Uncertified native batch for {key}.')
            original, = (row for row in result['rows'] if row['control']['donor']['asset_id'] == key)
            if (original['quality']['technical_pass'] is not True
                    or original['control']['donor'] != item['original_site'] or not original['model_vae_encode']):
                raise ValueError(f'Uncertified native output for {key}.')
            delivered = original['hypit']
            directory = receipt_file.parent / 'delivery'
        if delivered != item['delivery']:
            raise ValueError(f'Cohort delivery does not match the source receipt for {key}.')
        parent = {'path': directory / result['master']['file'], 'receipt': result['master']}
        if master and (parent['receipt']['file_sha256'] != master['receipt']['file_sha256']
                       or parent['receipt']['decoded_pcm_sha256'] != master['receipt']['decoded_pcm_sha256']):
            raise ValueError('Recorded environment masters are not byte-identical.')
        master = master or parent
        label = views[key]
        rows.append({'id': key, 'label': label, 'group': environment_group(label),
                     'path': directory / delivered['file'], 'receipt': delivered,
                     'source': source_row(catalog, item['original_site']), 'evidence_sha256': signature,
                     'technical_pass': True})

    return {'category': '环境', 'scope': '同一条原 H3 海岸母版，替换护栏外远景，保留原车、道路、运镜和原声。',
            'limitations': ['静态实景全景适合远景。近处地物的视差、动水和场景对车漆的重新照明需单独处理。',
                            '全部成片通过本轮技术门槛，业务画面验收仍待确认。'],
            'expected_count': 100, 'master': master, 'rows': rows, 'reference_second': 3,
            'review_checkpoints': [.33, 1.5, 3, 4.33, 5.58], 'cohort_proof_sha256': sha(cohort_path),
            'method': '授权实景参考 → 原 H3 潜空间编解码与隔离权重 → Hypit 输出',
            'audit_summary': (f'{cohort["actual_distinct_prepared_sources"]} 条源站点成片参加核验，'
                              f'{cohort["verified_cohort_pairs"]:,} 组配对检查。'
                              f'本组近似程度最高的两条，远景仍有 {cohort["minimum_selected_median_changed_area"]:.1%} '
                              '的像素达到测量差异线。')}


def fingerprint(value, label):
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise ValueError(f'Invalid SHA-256 for {label}.')
    return value


def film_receipt(row, label):
    receipt = row['receipt']
    for key in PROOF_KEYS[:3]:
        fingerprint(receipt[key], f'{label} {key}')
    if not receipt['hypit_build_id'] or type(receipt['decoded_frames']) is not int or receipt['decoded_frames'] < 1:
        raise ValueError(f'Actual Hypit delivery receipt required for {label}.')
    return {key: receipt[key] for key in PROOF_KEYS if key in receipt}


def source_record(source):
    details = {key: source[key] for key in SOURCE_KEYS if key in source}
    if not (details.get('asset_id') or details.get('label') or details.get('generator')):
        raise ValueError('Every variant needs the reference source or generation method.')
    for key in ('asset_url', 'license_url'):
        if details.get(key):
            parsed = urlsplit(details[key])
            if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password:
                raise ValueError(f'Unsafe public source reference for {key}.')
    return details


def clip_path(item, basedir):
    path = (basedir / item['path']).resolve(strict=True)
    if not path.is_file() or path.suffix.casefold() != '.mp4':
        raise ValueError(f'Expected a local MP4 file: {path.name}.')
    return path


def inspect_media(path):
    video, audio = layout(probe('ffprobe', path))
    if (video['codec_name'] != 'h264' or video['pix_fmt'] != 'yuv420p'
            or not audio or audio['codec_name'] != 'aac'):
        raise ValueError(f'{path.name} does not use the offline review H.264/AAC MP4 format.')
    fps = Fraction(video['avg_frame_rate'])
    frames = int(video['nb_frames'])
    duration = frames / fps
    if (fps.denominator != 1 or any(float(track['start_time']) != 0 or
            abs(float(track['duration']) - duration) >= .01 for track in (video, audio))):
        raise ValueError(f'{path.name} has incompatible video and audio clocks.')
    pictures = picture_frames('ffmpeg', path, int(fps), frames)
    decoded_rgb = hashlib.sha256(''.join(pictures).encode()).hexdigest()
    return {'width': video['width'], 'height': video['height'], 'duration': float(duration),
            'fps': video['avg_frame_rate'], 'frames': frames,
            'decoded_pcm_sha256': hashlib.sha256(pcm('ffmpeg', path)).hexdigest()}, decoded_rgb


def copy_and_inspect(entry, input_path, folder, sample):
    movie = folder / entry['file']
    shutil.copyfile(input_path, movie)
    if sha(movie) != entry['receipt']['file_sha256']:
        raise ValueError(f'MP4 bytes differ from the delivery receipt for {entry["id"]}.')
    entry['media'], decoded_rgb = inspect_media(movie)
    if (entry['media']['frames'] != entry['receipt']['decoded_frames']
            or decoded_rgb != entry['receipt']['decoded_rgb_frames_sha256']
            or entry['media']['decoded_pcm_sha256'] != entry['receipt']['decoded_pcm_sha256']):
        raise ValueError(f'MP4 cadence, decoded pictures or audio differ from the receipt for {entry["id"]}.')
    screenshot = folder / entry['poster']
    seek = min(sample, max(0., entry['media']['duration'] - .12))
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-ss', str(seek), '-i', str(movie), '-an',
                    '-frames:v', '1', '-filter_threads', '1', '-vf', 'scale=384:-2', '-threads', '1',
                    '-q:v', '3', '-update', '1', str(screenshot)], check=True, timeout=30)
    if not screenshot.is_file() or screenshot.stat().st_size == 0:
        raise ValueError(f'A sample image could not be extracted for {entry["id"]}.')


def create_manifest(spec, basedir, folder):
    rows = spec['rows']
    if (not isinstance(spec['category'], str) or not isinstance(spec['scope'], str)
            or not isinstance(spec['limitations'], list) or not all(isinstance(v, str) for v in spec['limitations'])):
        raise ValueError('Review category, scope and limitations must be descriptive text.')
    if type(spec['expected_count']) is not int or spec['expected_count'] < 1 or len(rows) != spec['expected_count']:
        raise ValueError('The selected cohort does not match its declared delivery count.')
    sample = float(spec.get('reference_second', 3))
    if sample < 0:
        raise ValueError('Reference second must be nonnegative.')
    master = {'id': 'master', 'label': '共同母版', 'file': 'videos/master.mp4', 'poster': 'posters/master.jpg',
              'receipt': film_receipt(spec['master'], 'master')}
    originals = [(master, clip_path(spec['master'], basedir))]
    ids = {'master'}
    rgb_checksums = {master['receipt']['decoded_rgb_frames_sha256']}
    for number, row in enumerate(rows, 1):
        key = row['id']
        receipt = film_receipt(row, key)
        rgb = receipt['decoded_rgb_frames_sha256']
        if not SLUG.fullmatch(key) or key in ids or rgb in rgb_checksums or row['technical_pass'] is not True:
            raise ValueError(f'Duplicate, unsafe, or unapproved technical output: {key}.')
        if receipt['decoded_pcm_sha256'] != master['receipt']['decoded_pcm_sha256']:
            raise ValueError(f'Original audio receipt does not match the common master for {key}.')
        ids.add(key)
        rgb_checksums.add(rgb)
        name = f'{number:03}-{key}'
        entry = {'id': key, 'label': row['label'], 'group': row.get('group', '变体'), 'note': row.get('note', ''),
                 'file': f'videos/{name}.mp4', 'poster': f'posters/{name}.jpg', 'receipt': receipt,
                 'source': source_record(row['source']), 'technical_pass': True,
                 'evidence_sha256': fingerprint(row['evidence_sha256'], key)}
        originals.append((entry, clip_path(row, basedir)))
    for name in ('videos', 'posters'):
        (folder / name).mkdir()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda item: copy_and_inspect(*item, folder, sample), originals))
    for entry, _ in originals:
        if entry['media'] != master['media']:
            raise ValueError(f'The common master clock, frame format or original audio differs for {entry["id"]}.')
    manifest = {key: spec[key] for key in ('category', 'scope', 'limitations', 'method', 'audit_summary',
                                          'cohort_proof_sha256', 'review_checkpoints') if key in spec}
    manifest.update({'schema': 1, 'reference_second': sample, 'master': master,
                     'rows': [entry for entry, _ in originals[1:]]})
    return manifest


PAGE = '''<!doctype html>
<html lang="zh-Hans">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' file:; media-src 'self' file:; base-uri 'none'; form-action 'none'">
<title>变体审片</title>
<style>
:root{color-scheme:dark;--background:#0d1418;--panel:#172126;--edge:#32434a;--copy:#f1f5f3;--muted:#b5c6c9;--ink:#a6e4d4}
*{box-sizing:border-box} body{margin:0;background:var(--background);color:var(--copy);font:16px/1.55 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}
main{max-width:1500px;margin:auto;padding:clamp(16px,3vw,44px)}
h1,h2,h3,p{margin:0} h1{font-size:clamp(29px,6vw,56px);line-height:1.12;letter-spacing:-.03em} h2{font-size:22px}
p{max-width:65em} .lead{margin:14px 0 7px;color:var(--muted)} .status{color:var(--ink);font-weight:650}
header{position:relative;padding:0 0 22px;border-bottom:1px solid var(--edge)} header a{display:inline-block;margin-top:12px}
a{color:var(--ink)} button,input,select{font:inherit;color:inherit;} button,input,select{border:1px solid var(--edge);border-radius:7px;background:var(--panel);padding:7px 10px} button{cursor:pointer}
button:hover,button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid var(--ink);outline-offset:2px}
button:disabled{opacity:.46;cursor:default} [hidden]{display:none!important}
.workspace{display:grid;grid-template-columns:minmax(0,1fr) minmax(240px,300px);gap:24px;margin-top:24px;align-items:start}
.surface{padding:16px;background:var(--panel);border:1px solid var(--edge);border-radius:9px;min-width:0}
.section-title{display:flex;align-items:baseline;flex-wrap:wrap;gap:6px 14px;margin-bottom:12px}
.section-title p,.elapsed,label,.note{color:var(--muted);font-size:.88rem}
.movies{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:12px}
figure{margin:0;min-width:0} video{display:block;width:100%;aspect-ratio:3/2;object-fit:contain;background:#090e11;border-radius:5px}
figcaption{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:4px 10px;margin:8px 0 0}
figcaption a{font-size:.83rem;white-space:nowrap}
.toolbar{display:flex;flex-wrap:wrap;gap:7px;align-items:center;margin:15px 0}
.toolbar button{background:#23343b}.toolbar .primary{background:var(--ink);color:#0d211c;border-color:transparent;font-weight:650}
.limits{margin-top:18px;border-top:1px solid var(--edge);padding-top:14px}.limits ul{padding-left:21px;color:var(--muted);margin:6px 0 0;font-size:.91rem}
details{margin-top:13px} summary{cursor:pointer;color:var(--ink)} dl{display:grid;grid-template-columns:auto minmax(0,1fr);gap:4px 12px;margin:6px 0 0;font-size:.83rem} dt{color:var(--muted)} dd{margin:0;overflow-wrap:anywhere}
aside label{display:block;margin:8px 0 4px} input,select{width:100%;background:#111c20}
.playlist{max-height:68vh;min-height:160px;overflow:auto;scrollbar-color:var(--edge) transparent;margin-top:12px;padding:2px 5px 2px 2px}
.playlist button{text-align:left;width:100%;display:grid;grid-template-columns:67px minmax(0,1fr);gap:10px;align-items:center;margin-bottom:7px;padding:5px;border-color:transparent}
.playlist button[aria-current=true]{background:#27423e;border-color:var(--ink)} .playlist img{display:block;width:67px;aspect-ratio:3/2;object-fit:cover;border-radius:4px}
.item-title{display:block;font-weight:650;line-height:1.32}.item-group{display:block;color:var(--muted);font-size:.78rem;margin-top:3px}
.error{color:#ffc29b}.below{margin-top:8px}
@media(max-width:920px){.workspace{grid-template-columns:1fr}.playlist{max-height:360px;display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:0 8px}aside{grid-row:1}.movies{gap:8px}}
@media(max-width:580px){.movies{grid-template-columns:1fr}.playlist{grid-template-columns:1fr;max-height:218px}.surface{padding:12px}}
</style>
<main>
  <header>
    <h1 id="title">变体审片</h1>
    <p class="lead" id="scope"></p>
    <p class="status" id="counts"></p>
    <a id="manifest-link" href="manifest.json">查看完整清单和校验信息</a>
  </header>
  <div class="workspace">
    <section class="surface" aria-labelledby="selection">
      <div class="section-title"><h2 id="selection"></h2><p id="variant-group"></p></div>
      <div class="movies">
        <figure><video id="mother" controls playsinline preload="metadata" aria-label="母版视频"></video>
          <figcaption><span>共同母版</span><a id="mother-download" download>打开母版 MP4</a></figcaption></figure>
        <figure><video id="variant" controls playsinline muted preload="metadata" aria-label="当前变体视频"></video>
          <figcaption><span>当前变体</span><a id="variant-download" download>打开变体 MP4</a></figcaption></figure>
      </div>
      <div class="toolbar" aria-label="播放对照操作">
        <button id="sync" class="primary" type="button">同步播放</button>
        <button id="previous" type="button">上一条</button>
        <button id="next" type="button">下一条</button>
        <span class="elapsed" id="elapsed"></span>
      </div>
      <div class="toolbar" id="checkpoints" aria-label="两侧跳转到同一秒"></div>
      <p id="feedback" role="status" aria-live="polite" class="note"></p>
      <p class="note below" id="variant-note"></p>
      <details><summary>本条来源与回执</summary><dl id="provenance"></dl></details>
      <div class="limits"><h3>本组范围与限制</h3><p class="note" id="method"></p>
        <p class="note" id="audit"></p><ul id="limits"></ul></div>
    </section>
    <aside class="surface" aria-labelledby="playlist-heading">
      <h2 id="playlist-heading">变体清单</h2>
      <label for="search">搜索场景或编号</label><input id="search" type="search" autocomplete="off">
      <label for="group">按类别查看</label><select id="group"><option value="">全部类别</option></select>
      <div class="playlist" id="playlist" aria-label="筛选结果"></div>
      <p class="note" id="match-count" role="status"></p>
    </aside>
  </div>
</main>
<script type="application/json" id="package">___PACKAGE_JSON___</script>
<script>
'use strict';
const get = id => document.getElementById(id);
const data = JSON.parse(get('package').textContent);
const mother = get('mother');
const variant = get('variant');
const playlist = get('playlist');
const search = get('search');
const group = get('group');
const sync = get('sync');
const feedback = get('feedback');
const ordinal = new Map(data.rows.map((row, index) => [row.id, index + 1]));
let current = data.rows[0];
let visible = data.rows;

function say(message, isError = false) {
  feedback.textContent = message;
  feedback.classList.toggle('error', isError);
}

function named(tag, words, className = '') {
  const element = document.createElement(tag);
  element.textContent = words;
  if (className) element.className = className;
  return element;
}

function linkFor(entry, player, anchor) {
  player.src = entry.file;
  player.poster = entry.poster;
  anchor.href = entry.file;
}

function property(table, label, value) {
  if (!value) return;
  const field = document.createElement('dd');
  field.append(value);
  table.append(named('dt', label), field);
}

function publicLink(url, name) {
  const link = named('a', name);
  link.href = url;
  link.target = '_blank';
  link.rel = 'noopener noreferrer';
  return link;
}

function reviewSource(row) {
  const source = row.source;
  const table = get('provenance');
  table.replaceChildren();
  const reference = source.label || source.generator || source.asset_id;
  property(table, '参考素材', source.asset_url ? publicLink(source.asset_url, reference) : reference);
  if (source.authors) property(table, '素材署名', Object.keys(source.authors).join('、'));
  property(table, '授权', source.license_url ? publicLink(source.license_url, source.license_id || '授权页') : source.license_id);
  property(table, '来源说明', source.license_note);
  property(table, 'Hypit 回执', row.receipt.hypit_build_id);
  property(table, '视频 SHA-256', row.receipt.file_sha256);
  property(table, '审计证据 SHA-256', row.evidence_sha256);
}

function markSelection() {
  for (const item of playlist.querySelectorAll('button')) item.setAttribute('aria-current', String(item.dataset.id === current.id));
  const position = visible.indexOf(current);
  get('previous').disabled = position <= 0;
  get('next').disabled = position < 0 || position >= visible.length - 1;
}

function select(row) {
  mother.pause();
  variant.pause();
  current = row;
  get('selection').textContent = `${String(ordinal.get(row.id)).padStart(3, '0')} · ${row.label}`;
  get('variant-group').textContent = row.group;
  get('variant-note').textContent = row.note;
  linkFor(row, variant, get('variant-download'));
  if (mother.readyState > 0) mother.currentTime = 0;
  variant.load();
  reviewSource(row);
  markSelection();
  say('');
  updateClock();
}

function renderList() {
  const query = search.value.trim().toLocaleLowerCase();
  visible = data.rows.filter(row => (!group.value || row.group === group.value) &&
    [row.label, row.group, row.id, String(ordinal.get(row.id)).padStart(3, '0')].some(value => value.toLocaleLowerCase().includes(query)));
  const cards = visible.map(row => {
    const button = document.createElement('button');
    button.type = 'button';
    button.dataset.id = row.id;
    const thumb = document.createElement('img');
    thumb.alt = '';
    thumb.loading = 'lazy';
    thumb.src = row.poster;
    const label = document.createElement('span');
    label.append(named('span', row.label, 'item-title'), named('span', `${ordinal.get(row.id)} · ${row.group}`, 'item-group'));
    button.append(thumb, label);
    button.addEventListener('click', () => select(row));
    return button;
  });
  playlist.replaceChildren(...cards);
  get('match-count').textContent = cards.length ? `显示 ${cards.length} / ${data.rows.length} 条` : '未找到匹配的变体';
  markSelection();
}

function updateClock() {
  get('elapsed').textContent = `母版 ${mother.currentTime.toFixed(2)} 秒 · 变体 ${variant.currentTime.toFixed(2)} 秒`;
  sync.textContent = mother.paused && variant.paused ? '同步播放' : '暂停两侧';
}

function ready() {
  if (mother.readyState > 0 && variant.readyState > 0) return true;
  say('视频正在载入。若页面未正常播放，请先完整解压目录，再打开 index.html。');
  return false;
}

function jump(time) {
  if (!ready()) return;
  mother.pause();
  variant.pause();
  mother.currentTime = time;
  variant.currentTime = time;
  say('');
  updateClock();
}

document.title = `${data.category}变体审片`;
get('title').textContent = document.title;
get('scope').textContent = data.scope;
get('counts').textContent = `1 条共同母版 · ${data.rows.length} 条经技术核验的实际变体`;
get('method').textContent = data.method || '';
get('audit').textContent = data.audit_summary || '';
get('limits').append(...data.limitations.map(value => named('li', value)));
for (const value of [...new Set(data.rows.map(row => row.group))]) group.add(new Option(value, value));
for (const value of data.review_checkpoints || [1, 2, 3]) {
  if (value < 0 || value >= data.master.media.duration) continue;
  const button = named('button', `${value.toFixed(2)} 秒`);
  button.type = 'button';
  button.addEventListener('click', () => jump(value));
  get('checkpoints').append(button);
}
for (const video of [mother, variant]) {
  for (const event of ['timeupdate', 'play', 'pause', 'ended']) video.addEventListener(event, updateClock);
  video.addEventListener('error', () => say('播放器无法读取视频。请使用下方 MP4 链接并确认所有视频已解压。', true));
}
linkFor(data.master, mother, get('mother-download'));
variant.muted = true;
sync.addEventListener('click', async () => {
  if (!ready()) return;
  if (!mother.paused || !variant.paused) {
    mother.pause();
    variant.pause();
    return;
  }
  if (mother.ended) mother.currentTime = 0;
  variant.currentTime = mother.currentTime;
  variant.muted = true;
  try { await Promise.all([mother.play(), variant.play()]); say(''); }
  catch { say('当前浏览器无法同步播放，请用两侧各自的播放键。', true); }
});
get('previous').addEventListener('click', () => select(visible[visible.indexOf(current) - 1]));
get('next').addEventListener('click', () => select(visible[visible.indexOf(current) + 1]));
search.addEventListener('input', renderList);
group.addEventListener('change', renderList);
select(current);
renderList();
</script>
</html>
'''


class EmbeddedManifest(HTMLParser):
    """Extract the same data the offline browser reads without requesting a file."""

    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.in_package = False
        self.parts = []
        self.file_links = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'script' and attrs.get('id') == 'package':
            self.in_package = True
        self.file_links.update(attrs[key] for key in ('href', 'src', 'poster') if attrs.get(key))

    def handle_endtag(self, tag):
        if tag == 'script':
            self.in_package = False

    def handle_data(self, data):
        if self.in_package:
            self.parts.append(data)


def verify_zip(archive):
    with ZipFile(archive) as package:
        members = set(package.namelist())
        if len(members) != len(package.infolist()):
            raise ValueError('The archive contains duplicate entries.')
        manifest = json.loads(package.read('manifest.json'))
        parsed = EmbeddedManifest()
        parsed.feed(package.read('index.html').decode('utf-8'))
        if json.loads(''.join(parsed.parts)) != manifest or parsed.file_links != {'manifest.json'}:
            raise ValueError('The offline page data or local links differ from the archived manifest.')
        required = {'index.html', 'manifest.json'}
        for entry in (manifest['master'], *manifest['rows']):
            if (not re.fullmatch(r'videos/[a-z0-9_-]+\.mp4', entry['file'])
                    or not re.fullmatch(r'posters/[a-z0-9_-]+\.jpg', entry['poster'])):
                raise ValueError(f'Unsafe or invalid local media link in {entry["id"]}.')
            required.update((entry['file'], entry['poster']))
            with package.open(entry['file']) as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != entry['receipt']['file_sha256']:
                    raise ValueError(f'Archived MP4 fails receipt verification for {entry["id"]}.')
            if not package.read(entry['poster']).startswith(b'\xff\xd8'):
                raise ValueError(f'Archived screenshot fails integrity check for {entry["id"]}.')
        if required != members or len(required) != 2 * len(manifest['rows']) + 4:
            raise ValueError('The archive manifest and its physical local assets do not agree.')
    return {'archive': str(archive.resolve()), 'sha256': sha(archive), 'bytes': archive.stat().st_size,
            'master': 1, 'variant_count': len(manifest['rows']), 'files': len(members)}


def package(spec, basedir, target, name):
    if not SLUG.fullmatch(name):
        raise ValueError('Package name must use lowercase letters, digits, hyphens or underscores.')
    target.mkdir(parents=True, exist_ok=True)
    final_folder, final_archive = target / name, target / f'{name}.zip'
    if final_folder.exists() or final_archive.exists():
        raise FileExistsError(f'A previous review package exists. Choose a new --name: {name}.')
    with TemporaryDirectory(prefix=f'.{name}-', dir=target) as stage:
        directory = Path(stage)
        folder = directory / name
        folder.mkdir()
        manifest = create_manifest(spec, basedir, folder)
        body = dump(manifest)
        (folder / 'manifest.json').write_text(body, encoding='utf-8')
        (folder / 'index.html').write_text(PAGE.replace('___PACKAGE_JSON___', body.replace('<', r'\u003c')),
                                          encoding='utf-8')
        temporary_archive = directory / final_archive.name
        with ZipFile(temporary_archive, 'w', allowZip64=True) as archive:
            for asset in sorted(path for path in folder.rglob('*') if path.is_file()):
                compression = ZIP_STORED if asset.suffix in ('.mp4', '.jpg') else ZIP_DEFLATED
                archive.write(asset, asset.relative_to(folder).as_posix(), compress_type=compression)
        result = verify_zip(temporary_archive)
        folder.rename(final_folder)
        temporary_archive.rename(final_archive)
    return {**result, 'archive': str(final_archive.resolve()), 'index': str((final_folder / 'index.html').resolve())}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--environment', type=Path, nargs='?', const=ENVIRONMENT,
                      help='Package the final audited environment cohort')
    mode.add_argument('--manifest', type=Path, help='Package a normalized category input JSON')
    mode.add_argument('--verify', type=Path, help='Recheck the receipt hashes and local links of an existing ZIP')
    parser.add_argument('--name', help='Archive stem. Required with --manifest')
    parser.add_argument('--out', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.verify:
        result = verify_zip(args.verify)
    elif args.environment:
        result = package(environment_spec(args.environment), args.environment.parent, args.out,
                         args.name or 'environment-review')
    elif args.name:
        result = package(load(args.manifest), args.manifest.parent, args.out, args.name)
    else:
        parser.error('--manifest requires --name')
    print(dump(result), end='')

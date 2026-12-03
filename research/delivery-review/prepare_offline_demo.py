"""Copy the verified, local Hypit deliveries into a browser-only demo folder."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / '.runtime'
REVIEWS = RUNTIME / 'remaining-delivery/review-packages'
DEFAULT_OUTPUT = ROOT / 'automotive-ad-offline-demo'
SLUG = re.compile(r'[a-z0-9][a-z0-9_-]{0,79}')
SHA256 = re.compile(r'[0-9a-f]{64}')


@dataclass(frozen=True)
class Clip:
    receipt: dict
    video: Path
    label: str
    note: str = ''
    poster: Path | None = None
    poster_sha256: str | None = None

    @property
    def id(self) -> str:
        return self.receipt['id']


@dataclass(frozen=True)
class Category:
    id: str
    label: str
    english_label: str
    scope: str
    detail: str
    master: Clip
    variants: list[Clip]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def local_clip(folder: Path, receipt: dict, label: str, note: str = '') -> Clip:
    return Clip(receipt, folder / receipt['file'], label, note)


def paint() -> Category:
    folder = RUNTIME / 'paint-grid-format/mixed/delivery'
    data = read_json(folder / 'delivery.json')
    audit = read_json(ROOT / 'research/paint-grid-format/evidence/mixed-summary.json')
    if sha256(folder / 'delivery.json') != audit['hypit_receipt_sha256']:
        raise ValueError('The latest paint receipt does not match the corresponding strict-color audit.')
    issues = set(audit['remaining_failures'])
    variants = [local_clip(folder, row, f"{row['order']['paint_zh']} · {row['order']['light_zh']}",
                           '严格色度时序待复核。' if row['id'] in issues else '通过当前严格色度时序筛查。')
                for row in data['variants']]
    return Category('paint', '车漆', 'Paint', '同一银车和海岸画面，改变车漆色调及车身光色。',
                    f"常规技术 {audit['primary_pass']}/100，严格色度时序 {audit['mixed_strict_pass']}/100。",
                    local_clip(folder, data['master'], '原 H3 银车母版'), variants)


def wheels() -> Category:
    folder = RUNTIME / 'replacement-wheel-batch'
    delivery = folder / 'validated/delivery'
    poster_dir = folder / 'validated/review'
    audit = read_json(poster_dir / 'summary.json')
    orders = read_json(folder / 'orders.json')['orders']
    variants = []
    for order in orders:
        name = order['id']
        record = read_json(delivery / f'{name}.json')['delivery']
        proof = audit['orders'][name]
        if record['file_sha256'] != proof['hypit_file_sha256']:
            raise ValueError(f'Wheel delivery differs from its final audit: {name}.')
        variants.append(Clip(record, delivery / record['file'],
                             f"{order['structure']['label']} · {order['finish']['label']}",
                             poster=poster_dir / f'{name}-poster.jpg', poster_sha256=proof['poster_jpg_sha256']))
    mother = read_json(folder / 'hypit/mother.json')['outputs'][0]
    master = Clip(mother, delivery / mother['file'], '原 H3 轮毂母版',
                  poster=poster_dir / 'master-poster.jpg', poster_sha256=audit['master_poster_jpg_sha256'])
    return Category('wheels', '轮毂', 'Wheels', '替换轮辐样式和表面材质，保留原车轮位与路面。',
                    f"轮毂动态与保护检查 {audit['motion_and_protection_all_checks_pass']}/100。", master, variants)


def badges() -> Category:
    folder = RUNTIME / 'replacement-badge-batch/delivery'
    data = read_json(folder / 'manifest.json')
    variants = [local_clip(folder, row['hypit'], f"{row['color_label']} · {row['motif_label']}")
                for row in data['variants']]
    return Category('badges', '车标', 'Badges', '保留盾形轮廓，替换珐琅底色和银色纹样。',
                    f"车标自动技术检查 {data['automatic_technical_qualified']}/100。",
                    local_clip(folder, data['master'], '原 H3 车标母版'), variants)


def reviewed(category_id: str, label: str, english_label: str, directory: str, detail: str) -> Category:
    folder = REVIEWS / directory
    data = read_json(folder / 'manifest.json')

    def clip(row: dict, name: str) -> Clip:
        receipt = dict(row['receipt'], id=row['id'])
        return Clip(receipt, folder / row['file'], name, row.get('note', ''), folder / row['poster'])

    variants = [clip(row, row['label']) for row in data['rows']]
    return Category(category_id, label, english_label, data['scope'], detail,
                    clip(data['master'], '原 H3 母版'), variants)


def weather() -> Category:
    data_root = RUNTIME / 'atmosphere-delivery/weather-selected'
    data = read_json(data_root / 'result.json')
    folder = data_root / 'delivery'
    shapes = {'horizon': '海平线雾', 'surface': '近海面雾', 'broken': '分段雾', 'rolling': '流动雾', 'lifted': '抬升雾'}
    motion = {'clearing': '渐散', 'steady': '平稳', 'approaching': '渐近'}
    variants = []
    for row in data['rows']:
        recipe = row['control']['recipe']
        label = f"{shapes[recipe['profile']]} · {motion[recipe['temporal_profile']]}"
        variants.append(local_clip(folder, row['hypit'], label,
                                   f"方案 {row['id']}，峰值权重 {recipe['peak_weight']:g}。"))
    pairs = data['actual_decode_fog_pairwise']
    return Category('weather', '天气', 'Weather', '只改变护栏外的远景雾层，沿用原车、道路和原声。',
                    f"远景雾技术检查 {data['technical_pass_count']}/100，可辨性 {pairs['passes']:,}/{pairs['pairs']:,} 对。",
                    local_clip(folder, data['master'], '原 H3 海岸母版'), variants)


def lighting() -> Category:
    folder = RUNTIME / 'replacement-light-batch/visibility-repair'
    data = read_json(folder / 'repaired-summary.json')
    manifest = read_json(ROOT / 'research/replacement-light-batch/evidence/full-guide-manifest.json')
    fixtures = {row['id']: row['fixture'] for row in manifest['rows']}
    variants = []
    for key, receipt in data['selected_deliveries'].items():
        _, azimuth, elevation, power, distance, diffusion, _ = fixtures[key]
        label = '柔光补光' if diffusion == 'soft' else '聚光补光'
        variants.append(local_clip(folder / 'selected', receipt, f'{label} · 仰角 {elevation:g}°',
                                   f'方位角 {azimuth:g}°，距离参数 {distance:g}，强度参数 {power:g}。'))
    pairs = data['pair_visibility']
    return Category('lighting', '光照', 'Lighting', '沿原车运动补光，保留原投影、玻璃和轮胎。',
                    f"补光技术检查 {data['technical_pass_count']}/100，可辨性 {pairs['passes']:,}/{pairs['pairs']:,} 对。",
                    local_clip(folder / 'selected', data['mother'], '原 H3 车身母版'), variants)


def categories() -> list[Category]:
    return [paint(), wheels(), badges(),
            reviewed('environments', '环境', 'Environment', 'environment-review',
                     '从 108 条实际成片中筛选 100 条，远景可辨性 4,950/4,950 对。'),
            reviewed('passengers', '人物', 'Passengers', 'portrait-review',
                     '100 条修后成片通过时长、原声与保护检查，部分领口仍有色带。'),
            weather(), lighting(),
            reviewed('vehicle-models', '车型', 'Vehicle Models', 'vehicle-side-review',
                     '仅当前宽侧视机位，实际导出四门轿车和四门旅行车两条。')]


def write_clip(clip: Clip, group: str, output: Path) -> tuple[dict, int]:
    base = f'media/{group}/{clip.id}'
    video = output / f'{base}.mp4'
    poster = output / f'{base}.jpg'
    shutil.copyfile(clip.video, video)
    digest = clip.receipt['file_sha256']
    if not SHA256.fullmatch(digest) or sha256(video) != digest:
        raise ValueError(f'Copied video differs from its verified Hypit receipt: {base}.')
    if clip.poster is not None:
        shutil.copyfile(clip.poster, poster)
        expected = clip.poster_sha256 or sha256(clip.poster)
        if sha256(poster) != expected:
            raise ValueError(f'Copied poster differs from the reviewed still: {base}.')
    else:
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-ss', '3', '-i', str(video), '-an',
                        '-frames:v', '1', '-filter_threads', '1', '-vf', 'scale=384:-2', '-threads', '1',
                        '-q:v', '3', '-update', '1', str(poster)], check=True, timeout=30)
    with poster.open('rb') as stream:
        if stream.read(3) != b'\xff\xd8\xff':
            raise ValueError(f'Invalid JPEG poster: {base}.')
    row = {'id': clip.id, 'label': clip.label, 'video': f'{base}.mp4', 'poster': f'{base}.jpg',
           'note': clip.note, 'sha256': digest,
           'receipt': {key: clip.receipt[key] for key in ('hypit_build_id', 'decoded_frames', 'decoded_pcm_sha256')}}
    return row, video.stat().st_size + poster.stat().st_size


def render_category(category: Category, output: Path) -> tuple[dict, int]:
    clips = [category.master, *category.variants]
    expected = 2 if category.id == 'vehicle-models' else 100
    if len(category.variants) != expected or category.master.id != 'master':
        raise ValueError(f'Unexpected number of verified deliveries: {category.id}.')
    if (any(not SLUG.fullmatch(clip.id) or clip.receipt['decoded_frames'] != 144 for clip in clips)
            or len({clip.id for clip in clips}) != len(clips)
            or len({clip.receipt['decoded_rgb_frames_sha256'] for clip in clips}) != len(clips)
            or len({clip.receipt['decoded_pcm_sha256'] for clip in clips}) != 1):
        raise ValueError(f'Deliveries disagree on identifiers, frames, or original audio: {category.id}.')
    (output / 'media' / category.id).mkdir(parents=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        files, sizes = zip(*pool.map(lambda clip: write_clip(clip, category.id, output), clips), strict=True)
    item = {'id': category.id, 'label': category.label, 'englishLabel': category.english_label,
            'scope': category.scope, 'detail': category.detail, 'master': files[0], 'variants': files[1:]}
    print(f'{category.id}: {len(files) - 1} variants plus master', flush=True)
    return item, sum(sizes)


def build(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() or (output / name).is_symlink() for name in ('media', 'catalog.js')):
        raise ValueError('Choose an output directory without an existing generated media collection.')
    with TemporaryDirectory(prefix='.prepare-media-', dir=output) as work:
        stage = Path(work)
        catalog, sizes = zip(*(render_category(category, stage) for category in categories()), strict=True)
        videos = list((stage / 'media').rglob('*.mp4'))
        posters = list((stage / 'media').rglob('*.jpg'))
        if (len(videos) != 710 or len(posters) != 710
                or any(path.is_symlink() or not path.relative_to(stage).as_posix().isascii()
                       for path in (stage / 'media').rglob('*'))):
            raise ValueError('The demo is missing video or poster files, or it contains nonportable paths.')
        (stage / 'catalog.js').write_text(
            'window.AUTOMOTIVE_DEMO_CATALOG = '
            + json.dumps({'categories': catalog}, ensure_ascii=False, separators=(',', ':')) + ';\n',
            encoding='utf-8',
        )
        (stage / 'media').rename(output / 'media')
        (stage / 'catalog.js').rename(output / 'catalog.js')
    print(f'8 categories, 702 variants, 710 MP4 files and 710 JPEGs, {sum(sizes):,} media bytes.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT,
                        help='Directory for generated media and browser catalog.')
    build(parser.parse_args().output.resolve())

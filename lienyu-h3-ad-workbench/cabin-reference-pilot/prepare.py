"""Create paired starting images with an identical driver side and freeze the comparison."""
import hashlib
import io
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'cabin-passenger-pilot'
SEEDS = [25201, 25202]
FRAME = 120
EMPTY_LIMIT = 192
OCCUPIED_LIMIT = 214


def decode(path, frame):
    args = ['ffmpeg', '-v', 'error', '-i', str(path), '-vf', f'select=eq(n\\,{frame})',
            '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'png', '-']
    return Image.open(io.BytesIO(subprocess.check_output(args))).convert('RGB')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    inputs = ROOT / 'inputs'
    inputs.mkdir(exist_ok=True)
    original = json.loads((OLD / 'design.json').read_text())
    design = {
        'seeds': SEEDS, 'common': original['common'], 'arms': original['arms'],
        'width': 384, 'height': 256, 'duration': 6, 'steps': 4,
        'fixed_reference_frame': FRAME, 'protect_right_from_x': OCCUPIED_LIMIT,
        'reference_method': 'Full empty frame. For occupied, copy left of x=192 from same-seed occupied at frame 120; feather x192..213 toward empty. Entire right x214..383 unchanged.',
        'eval_frames': [12, 48, 84, 120], 'additional_motion_check': 'Full 144-frame decode, unique RGB frames and adjacent-frame mean difference. Six extra samples at frames 0,24,48,72,96,143.',
        'visual_criteria': ['seat state and mustard coat at every scheduled frame', 'same driver apparent face/clothing, wheel side and visible wheel shape', 'mirror, headliner and dashboard position relative to initial reference', 'both hands and their visible wheel contact when resolvable'],
        'metrics': 'Absolute RGB difference versus supplied reference on right x214..383, all frames after frame zero. Fixed coordinates measure combined motion and appearance. PCM equality versus text baseline, not audio quality.',
        'references': {},
    }
    mask = Image.new('L', (384,256), 0)
    draw = ImageDraw.Draw(mask)
    for x in range(OCCUPIED_LIMIT):
        a = min(255, round(255*(OCCUPIED_LIMIT-x)/(OCCUPIED_LIMIT-EMPTY_LIMIT)))
        draw.line((x,0,x,255), fill=a)
    for seed in SEEDS:
        source = {arm: OLD/'results'/f'{seed}-{arm}'/'video.mp4' for arm in original['arms']}
        empty = decode(source['empty'], FRAME)
        occupied = Image.composite(decode(source['occupied'], FRAME), empty, mask)
        assert occupied.crop((214,0,384,256)).tobytes() == empty.crop((214,0,384,256)).tobytes()
        for arm, im in [('empty',empty),('occupied',occupied)]:
            key = f'{seed}-{arm}'
            dest = inputs/f'{key}.png'
            im.save(dest)
            design['references'][key] = {'sha256':digest(dest),'empty_source':digest(source['empty']),
                           'occupied_source':digest(source['occupied']) if arm=='occupied' else None}
    (ROOT/'design.json').write_text(json.dumps(design,ensure_ascii=False,indent=2)+'\n')

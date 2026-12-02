"""Validate each submitted graph, fully decode all four outputs, and build a contact sheet."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
DESIGN = json.loads((ROOT / 'design.json').read_text())
TIMES = DESIGN['audit_frames_zero_based']


def cmd(argv):
    return subprocess.run(argv, check=True, capture_output=True).stdout


def sha(content):
    return hashlib.sha256(content).hexdigest()


def collect(seed, arm, summary):
    directory = RESULTS / f'{seed}-{arm}'
    meta = json.loads((directory / 'receipt.json').read_text())
    graph = json.loads((directory / 'workflow.json').read_text())['prompt']
    history = json.loads((directory / 'history.json').read_text())
    assert meta['sha256'] == sha((directory/'video.mp4').read_bytes())
    assert meta['prompt_id'] in [r['prompt_id'] for r in summary['runs']]
    assert history['status']['completed'] and history['prompt'][1] == meta['prompt_id']
    assert graph['7']['inputs']['prompt'] == DESIGN['common'] + ' ' + DESIGN['arms'][arm]
    assert graph['8']['inputs']['noise_seed'] == seed
    settings = json.loads(json.dumps(graph))
    del settings['7']['inputs']['prompt'], settings['16']['inputs']['filename_prefix']
    settings_hash = sha(json.dumps(settings, sort_keys=True, separators=(',',':')).encode())
    path = str(directory/'video.mp4')
    probe = json.loads(cmd(['ffprobe','-v','error','-count_frames','-show_streams','-of','json',path]))['streams']
    info = next(x for x in probe if x['codec_type']=='video')
    audio = next(x for x in probe if x['codec_type']=='audio')
    assert (info['width'],info['height'],info['avg_frame_rate'],int(info['nb_read_frames'])) == (384,256,'24/1',144)
    raw = cmd(['ffmpeg','-v','error','-xerror','-i',path,'-map','0:v','-f','rawvideo','-pix_fmt','rgb24','-'])
    assert len(raw) == 384 * 256 * 3 * 144
    samples = cmd(['ffmpeg','-v','error','-xerror','-i',path,'-map','0:a','-f','s16le','-acodec','pcm_s16le','-'])
    assert samples
    frames = [Image.frombytes('RGB',(384,256),raw[i*384*256*3:(i+1)*384*256*3]) for i in TIMES]
    return ({'seed':seed,'arm':arm,'file_sha256':meta['sha256'],'prompt_id':meta['prompt_id'],
             'same_seed_control_graph_sha256':settings_hash,'frame_count':144,'width':384,'height':256,
             'fps':'24/1','duration_s':float(info['duration']),'audio_hz':int(audio['sample_rate']),
             'audio_pcm_s16_sha256':sha(samples),'video_rgb_sha256':sha(raw),
             'sample_frames':TIMES,'audio_bytes':len(samples)},frames)


def sheet(rows):
    font_path = os.environ.get('CJK_FONT','/System/Library/Fonts/Hiragino Sans GB.ttc')
    font = ImageFont.truetype(font_path,25)
    small = ImageFont.truetype(font_path,19)
    img = Image.new('RGB',(1276,897),'white')
    draw = ImageDraw.Draw(img)
    draw.text((17,13),'同一个种子，改变副驾驶座的乘员要求',fill='#122732',font=font)
    for i, idx in enumerate(TIMES):
        draw.text((130+288*i,59),f'{idx/24:g} 秒   第 {idx} 帧',fill='#244450',font=small)
    for i,(meta,frames) in enumerate(rows):
        top = 92 + 199*i
        draw.text((12,top+54),str(meta['seed']),fill='#1D3A48',font=small)
        draw.text((12,top+83),'空副驾' if meta['arm']=='empty' else '黄衣乘客',fill='#1D3A48',font=small)
        for j,one in enumerate(frames):
            img.paste(one.resize((282,188),Image.Resampling.LANCZOS),(116+288*j,top))
    img.save(RESULTS / 'comparison.jpg',quality=93,subsampling=0)


def main():
    summary = json.loads((RESULTS/'remote-summary.json').read_text())
    assert summary['design_sha256'] == sha((ROOT/'design.json').read_bytes())
    assert summary['same_service_pids']
    rows=[collect(seed,arm,summary) for seed in DESIGN['seeds'] for arm in DESIGN['arms']]
    for seed in DESIGN['seeds']:
        assert len({r[0]['same_seed_control_graph_sha256'] for r in rows if r[0]['seed']==seed})==1
    sheet(rows)
    review = json.loads((ROOT / 'review.json').read_text())
    occupancy = {}
    for arm, expected in [('empty', 'empty'), ('occupied', 'seated_in_mustard')]:
        labels = [review['labels'][f'{seed}-{arm}'] for seed in DESIGN['seeds']]
        assert all(len(items) == len(TIMES) for items in labels)
        occupancy[arm] = {
            'matched_frames':sum(value == expected for group in labels for value in group),
            'total_frames':sum(map(len, labels)),
            'all_four_pass_clips':sum(all(value == expected for value in group) for group in labels),
            'total_clips':len(labels)}
    driver = [flag for values in review['navy_driver_visible_on_image_right_and_wheel_on_same_side'].values() for flag in values]
    comparisons = []
    for seed in DESIGN['seeds']:
        pair = [meta for meta,_ in rows if meta['seed'] == seed]
        comparisons.append({'seed':seed,'audio_preserved':pair[0]['audio_pcm_s16_sha256']==pair[1]['audio_pcm_s16_sha256'],
            'both_occupancy_arms_pass_all_sample_points':
                all(x == 'empty' for x in review['labels'][f'{seed}-empty']) and
                all(x == 'seated_in_mustard' for x in review['labels'][f'{seed}-occupied'])})
    (RESULTS/'visual-score.json').write_text(json.dumps({'method':review['method'],'occupancy':occupancy,
        'driver_side_and_wheel':{'matched':sum(driver),'total':len(driver)},'paired_outcomes':comparisons},indent=2)+'\n')
    (RESULTS/'media-audit.json').write_text(json.dumps({'graph_controls_match_within_seed':True,
        'all_four_original_service_pids_retained':True,'outputs':[row[0] for row in rows]},indent=2)+'\n')


if __name__ == '__main__':
    main()

"""Independently probe finished Hypit landscape videos and prepare their contact sheet."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT/'.runtime/remaining-delivery'
FONT = '/System/Library/Fonts/Hiragino Sans GB.ttc'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text())


def probe(path, expected):
    if sha(path) != expected['file_sha256']:
        raise ValueError(f'Hypit output differs from its registered delivery: {path.name}.')
    fields = 'stream=width,height,nb_frames,avg_frame_rate,duration'
    stream, = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries',fields,'-of','json',str(path)],timeout=25))['streams']
    audio = subprocess.check_output(['ffmpeg','-v','error','-nostdin','-i',str(path),'-vn',
        '-c:a','pcm_s16le','-ac','2','-ar','48000','-f','s16le','-'],timeout=25)
    if ((stream['width'], stream['height'], stream['avg_frame_rate'], int(stream['nb_frames'])) != (576,384,'24/1',144)
            or abs(float(stream['duration']) - 6.) >= .01 or len(audio) != 288000*4
            or hashlib.sha256(audio).hexdigest() != expected['decoded_pcm_sha256']):
        raise ValueError(f'The verified master clock or audio has changed: {path.name}.')


def extract(path, moment):
    output = subprocess.check_output(['ffmpeg','-v','error','-nostdin','-i',str(path),'-vf',
        f'select=eq(n\\,{moment})','-frames:v','1','-threads','1','-f','image2pipe','-c:v','png','-'],timeout=25)
    return Image.open(BytesIO(output)).convert('RGB')


def review(work, output):
    output.mkdir(parents=True, exist_ok=True)
    records = []
    missing = []
    mother = None
    all_builds = {}
    for run in sorted((work/'npu-runs').glob('env-*')):
        receipt = run/'result.json'
        if not receipt.is_file():
            missing.append(run.name)
            continue
        batch = load(receipt)
        if batch['status'] != 'complete' or not batch['production_processes_unchanged'] or batch['new_text_to_video_calls'] != 0:
            raise ValueError(f'Unusable original H3 batch: {run.name}.')
        if mother and batch['master']['file_sha256'] != mother['file_sha256']:
            raise ValueError('Completed panoramas were not made on the same source shot.')
        mother = batch['master']
        all_builds.update({item['build_id']: item for item in batch['hypit_builds']})
        for row in batch['rows']:
            donor = row['control']['donor']
            asset = donor['asset_id']
            if row['id'] != 'pano-'+asset.replace('_','-') or donor['license_id'] != 'CC0-1.0':
                raise ValueError(f'The delivery is not tied to the registered reference: {asset}.')
            if row['hypit']['decoded_pcm_sha256'] != mother['decoded_pcm_sha256'] or not row['model_vae_encode']:
                raise ValueError(f'Delivery is missing its original audio or independent guide encode: {asset}.')
            records.append((run/'delivery'/row['hypit']['file'], row))
    keys = [row['control']['donor']['asset_id'] for _,row in records]
    if len(set(keys)) != len(keys) or len({row['hypit']['decoded_rgb_frames_sha256'] for _,row in records}) != len(records):
        raise ValueError('Completed environment runs include duplicate original locations or decoded films.')

    def frame_sample(entry):
        clip,row = entry
        probe(clip,row['hypit'])
        return [extract(clip,moment).resize((246,164),Image.Resampling.LANCZOS) for moment in (8,72,134)]

    with ThreadPoolExecutor(max_workers=4) as pool:
        tiles = list(pool.map(frame_sample, records))
    title=ImageFont.truetype(FONT,22)
    small=ImageFont.truetype(FONT,14)
    for low in range(0,len(tiles),9):
        sheet=Image.new('RGB',(854,60+190*min(9,len(tiles)-low)),'#142835')
        board=ImageDraw.Draw(sheet)
        board.text((13,14),'实际 Hypit 成片 · 同母版三时刻',font=title,fill='#f2f5f7')
        for index, pictures in enumerate(tiles[low:low+9]):
            _,row = records[low+index]
            y=56+190*index
            status='机器门槛通过' if row['quality']['technical_pass'] else '机器门槛待复验'
            board.text((13,y),row['control']['donor']['asset_id']+'  '+status,font=small,fill='#cae3ea')
            for c,picture in enumerate(pictures): sheet.paste(picture,(13+276*c,y+20))
        sheet.save(output/f'actual-environments-{low//9+1:02d}.jpg',quality=92,subsampling=0)
    summary={'complete_panorama_renders':len(records),'technical_pass_count':sum(row['quality']['technical_pass'] for _,row in records),
             'unfinished_batches':missing,'new_text_to_video_calls_for_variants':0,'base_master':mother,
             'distinct_hypit_builds':len(all_builds),'hypit_wall_seconds':sum(item['build_wall_s'] for item in all_builds.values()),
             'guide_encode_seconds':sum(row['model_vae_encode']['seconds'] for _,row in records),
             'variant_decode_seconds':sum(row['model_vae_decode']['seconds'] for _,row in records),
             'business_approval':'requires separate visual and commercial sign-off',
             'rows':[{'id':row['id'],'asset':row['control']['donor'],'actual_mp4_filename':path.name,
                      'delivery':row['hypit'],'quality':row['quality']} for path,row in records]}
    (output/'review-audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({key:summary[key] for key in ('complete_panorama_renders','technical_pass_count','unfinished_batches')},ensure_ascii=False))


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,default=RUNTIME/'environment-batches')
    cli.add_argument('--output',type=Path,default=RUNTIME/'environment-audit')
    args=cli.parse_args()
    review(args.work,args.output)

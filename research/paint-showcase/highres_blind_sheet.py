"""Draw balanced anonymous full-frame evidence from two six-second deliveries."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess

import numpy as np
from PIL import Image, ImageDraw

WIDTH, HEIGHT, FRAME_COUNT = 576, 384, 144
INDICES = tuple(range(6, FRAME_COUNT, 12))


def frames(path):
    raw = subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(path),'-map','0:v:0','-an',
                                   '-vf',f'scale={WIDTH}:{HEIGHT}:flags=lanczos','-f','rawvideo','-pix_fmt','rgb24','-'],timeout=35)
    if len(raw) != FRAME_COUNT * WIDTH * HEIGHT * 3:
        raise ValueError('Expected both source pictures to be full 144-frame clips')
    return np.frombuffer(raw,np.uint8).reshape(FRAME_COUNT,HEIGHT,WIDTH,3)


def build(first, second, output, seed):
    clips = [first, second]
    random.Random(seed).shuffle(clips)
    first_frames, second_frames = (frames(path) for path in clips)
    output.mkdir(parents=True,exist_ok=True)
    # Fixed rendering and frame choices. Only A/B ordering is randomized.
    for page in range(3):
        canvas = Image.new('RGB',(988,1335),'#192126')
        draw = ImageDraw.Draw(canvas)
        for row, i in enumerate(INDICES[page*4:page*4+4]):
            top = 15 + row*330
            for col, video in enumerate((first_frames,second_frames)):
                left = 15 + col*486
                draw.text((left,top),'AB'[col] + f'  {i/24:.2f}s',fill='#ffffff')
                canvas.paste(Image.fromarray(video[i]).resize((471,314),Image.Resampling.LANCZOS),(left,top+14))
        canvas.save(output/f'panel-{page+1}.jpg',quality=96,subsampling=0)
    key = {}
    for tag, path in zip('AB',clips,strict=True):
        with path.open('rb') as source:
            key[tag] = {'role':'derived' if path==first else 'independent_direct',
                        'sha256':hashlib.file_digest(source,'sha256').hexdigest()}
    (output/'answer-key.json').write_text(json.dumps({'samples':list(INDICES),'order':key},indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--derived',type=Path,required=True)
    parser.add_argument('--direct',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=20713)
    args = parser.parse_args()
    build(args.derived.resolve(),args.direct.resolve(),args.out.resolve(),args.seed)

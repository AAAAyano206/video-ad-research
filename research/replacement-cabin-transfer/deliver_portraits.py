"""Render registered fictional-source identities on the original H3 empty cabin."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RUNTIME=ROOT/'.runtime/remaining-delivery'
sys.path.insert(0,str(HERE.parent/'replacement-weather-batch'))
from deliver_batch import run as deliver


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text())


def register(inputs, output, cases, master):
    fingerprints={}
    eye_track=None
    for name in cases:
        if not re.fullmatch(r'p-[a-f0-9]{10}-[1-5]{2}',name):
            raise ValueError(f'Invalid distinct portrait registration: {name}.')
        source=inputs/'bulk-controls'/name
        receipt=load(source/'control.json')
        photo=receipt['source']
        if not re.fullmatch(r'plate-[a-z]+\.png',photo['sheet_file']):
            raise ValueError(f'Portrait has no registered synthetic source plate: {name}.')
        palette=inputs/'bulk-sheets'/photo['sheet_file']
        if palette not in fingerprints:
            fingerprints[palette]=digest(palette)
        if (receipt['id']!=name or receipt['frames']!=144 or receipt['source_sha256']!=master[1]
                or receipt['controls_sha256']!=digest(source/'controls.npz')
                or photo['sheet_sha256']!=fingerprints[palette] or photo['original_h3_source']
                or photo['source_medium']!='fictional ImageGen portrait grid'):
            raise ValueError(f'Portrait is not a distinct registered reference on the verified original cabin: {name}.')
        if eye_track and receipt['h3_posture_controls_sha256']!=eye_track:
            raise ValueError('The locked original cabin posture changed within this group.')
        eye_track=receipt['h3_posture_controls_sha256']
        placed=output/'guides'/name
        placed.parent.mkdir(exist_ok=True,parents=True)
        if not placed.exists():
            placed.symlink_to(source,target_is_directory=True)
        if placed.resolve()!=source.resolve():
            raise ValueError(f'The registered identity already uses another guide: {name}.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=RUNTIME/'person-synthetic')
    p.add_argument('--work',type=Path,default=RUNTIME/'person-batches')
    p.add_argument('--name',required=True)
    p.add_argument('--worker',type=int,choices=(2,4),required=True)
    p.add_argument('cases',nargs='+')
    args=p.parse_args()
    if len(args.cases)!=len(set(args.cases)) or not re.fullmatch('[a-z0-9-]+',args.name):
        p.error('Choose distinct fictional identity IDs and a new safe batch name.')
    source=ROOT/'lienyu-h3-ad-workbench/cabin-reference-pilot/results/25201-empty/video.mp4'
    origin=load(ROOT/'.runtime/replacement-cabin-transfer/master-receipt.json')
    if (origin['checkpoint']!='minimax_h3_fl2va_int8_convrot.safetensors' or digest(source)!=origin['video_sha256']):
        raise ValueError('The archived original H3 cabin master does not match its actual generation receipt.')
    master=(source,origin['video_sha256'])
    register(args.inputs.resolve(),args.work.resolve(),args.cases,master)
    deliver(args.work,args.name,args.cases,[args.worker],grouped_decode=True,master=master)

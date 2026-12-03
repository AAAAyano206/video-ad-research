"""Batch real original H3 VAE and Hypit renders of verified landscape guides."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/'replacement-weather-batch'))
from deliver_batch import run as deliver  # Shared original H3/VAE, projection, Hypit and checkpoint engine.


def fingerprint(path, algorithm):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def prepare_assets(panoramas, output, assets):
    registered = []
    for asset in assets:
        if not re.fullmatch(r'[a-z0-9_]+', asset):
            raise ValueError(f'Invalid panorama identifier: {asset}.')
        folder = panoramas/asset
        provenance = json.loads((folder/'control.json').read_text())
        donor = provenance['donor']
        reference = panoramas/'raw'/f'{asset}.hdr'
        if (donor['asset_id'] != asset or donor['asset_url'] != f'https://polyhaven.com/a/{asset}'
                or donor['license_id'] != 'CC0-1.0' or donor['official_md5'] != fingerprint(reference, 'md5')
                or donor['raw_sha256'] != fingerprint(reference, 'sha256') or provenance['frames'] != 144
                or not provenance['preview_original_pcm_identical']
                or provenance['original_car_road_unmasked_pixels_changed'] != 0):
            raise ValueError(f'{asset} is missing a verified CC0 source reference or protected six-second guide.')
        key = 'pano-' + asset.replace('_', '-')
        placed = output/'guides'/key
        placed.parent.mkdir(exist_ok=True, parents=True)
        if not placed.exists():
            placed.symlink_to(folder, target_is_directory=True)
        if placed.resolve() != folder.resolve():
            raise ValueError(f'The registered environment order {key} changed its guide folder.')
        registered.append(key)
    return registered


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--panoramas', type=Path, default=ROOT/'.runtime/replacement-environment-library/panoramas')
    cli.add_argument('--work', type=Path, default=ROOT/'.runtime/remaining-delivery/environment-batches')
    cli.add_argument('--name', required=True)
    cli.add_argument('--worker', type=int, choices=(2, 4), required=True)
    cli.add_argument('assets', nargs='+')
    args = cli.parse_args()
    if len(set(args.assets)) != len(args.assets) or not re.fullmatch('[a-z0-9-]+', args.name):
        cli.error('Choose a unique list of real source assets and a safe batch identifier.')
    orders = prepare_assets(args.panoramas.resolve(), args.work.resolve(), args.assets)
    deliver(args.work, args.name, orders, [args.worker], grouped_decode=True)

"""Verify source linkage, bounded case claims, and playback metadata for the model proof."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def ff(*argv: str | Path) -> bytes:
    return subprocess.check_output(list(map(str, argv)), timeout=35)


def pcm(source: Path) -> bytes:
    return ff('ffmpeg', '-nostdin', '-v', 'error', '-i', source, '-map', '0:a:0',
              '-ar', '48000', '-ac', '2', '-c:a', 'pcm_s16le', '-f', 's16le', '-')


def streams(source: Path) -> dict:
    probe = ff('ffprobe', '-v', 'error', '-show_streams', '-of', 'json', source)
    entries = json.loads(probe)['streams']
    return {entry['codec_type']: entry for entry in entries}


def verify(require_source: bool) -> None:
    receipt = json.loads((HERE/'model-orbit-receipt.json').read_text())
    original = ROOT/receipt['native_original_source']
    if (require_source or original.exists()) and sha256(original) != receipt['source_sha256']:
        raise ValueError('Original H3 source fingerprint failed')
    audio = receipt['hypit_receipt']['audio']
    for name, expected in receipt['public_previews_sha256'].items():
        path = HERE/name
        if sha256(path) != expected:
            raise ValueError(f'Public preview fingerprint failed: {name}')
        if path.suffix != '.mp4':
            continue
        record = streams(path)
        video = record['video']
        duration = float(video['duration'])
        geometry_ok = video['codec_name'] == 'h264' and video['pix_fmt'] == 'yuv420p'
        clock_ok = duration == 6 and int(video['nb_frames']) == 144 and video['avg_frame_rate'] == '24/1'
        decoded_pcm = hashlib.sha256(pcm(path)).hexdigest()
        if not (geometry_ok and clock_ok and decoded_pcm == audio['source_decoded_pcm_sha256']):
            raise ValueError(f'Preview format, clock or original audio failed: {name}')
    gates = receipt['stage_gates']
    witnesses = receipt['holdout_alignment']
    if not (witnesses['registered_holdout_contact_p95_px'] <= gates['registered_holdout_contact_p95_max_px']
            and witnesses['frozen_aligned_holdout_contact_p95_px'] >= gates['failed_frozen_p95_min_px']
            and witnesses['range_azimuth_deg'] >= gates['camera_orbit_min_deg']):
        raise ValueError('Contact witness or camera range failed')
    if receipt['native_path_used']:
        weight = receipt['native_isolated_weight']
        calls = receipt['native_isolated_original_h3_receipts']
        if (weight['rank'] != 3 or weight['heldout_activation_rmse_after'] >= weight['heldout_activation_rmse_before']
                or weight['outside_context_cells_changed'] or not receipt['acceptance']['native_picture_contribution_present']):
            raise ValueError('Isolated weight or observable effect failed')
        if any(not x['checkpoint_disk_identity_unchanged'] or not x['resident_processes_unchanged']
               or x['production_weight_written'] or x['worker_queue_submissions'] for x in calls.values()):
            raise ValueError('Protected production environment identity check failed')
    print(json.dumps({'source_available': original.exists(), 'browser_previews': 'verified',
                      'scoped_geometry': receipt['acceptance']['verified_scoped_geometry_scene_delivery'],
                      'native_path_used': receipt['native_path_used'],
                      'photoreal_gate': receipt['acceptance']['matches_photoreal_h3_direct_generation']}, indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--require-source', action='store_true')
    verify(parser.parse_args().require_source)

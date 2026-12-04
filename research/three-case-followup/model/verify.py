"""Verify published media and audit links for the real single-vehicle follow-up."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def command(*args: str | Path) -> bytes:
    return subprocess.check_output(list(map(str, args)), timeout=25)


def video(path: Path, source_audio: str) -> None:
    results = json.loads(command('ffprobe', '-v', 'error', '-show_streams', '-of', 'json', path))
    streams = {row['codec_type']: row for row in results['streams']}
    picture, sound = streams['video'], streams['audio']
    assert picture['codec_name'] == 'h264' and picture['pix_fmt'] == 'yuv420p'
    assert float(picture['duration']) == 6. and int(picture['nb_frames']) == 144
    assert picture['avg_frame_rate'] == '24/1' and sound['codec_name'] == 'aac'
    pcm = command('ffmpeg', '-nostdin', '-v', 'error', '-i', path, '-map', '0:a:0',
                  '-ar', '48000', '-ac', '2', '-c:a', 'pcm_s16le', '-f', 's16le', '-')
    assert hashlib.sha256(pcm).hexdigest() == source_audio


def verify(preview: bool) -> None:
    artifact = 'real-car-preview-receipt.json' if preview else 'real-car-receipt.json'
    base = HERE.parents[2]/'.runtime/three-case-followup/model/prereview-browser' if preview else HERE
    receipt = json.loads((base/artifact).read_text())
    media = receipt['public_media_sha256']
    original_audio = receipt['output']['actual_hypit_receipt']['audio']['source_decoded_pcm_sha256']
    for name, expected in media.items():
        path = base/name
        if preview and not path.exists():
            path = HERE/name
        assert sha256(path) == expected, f'Preview bytes changed for {name}'
        if path.suffix == '.mp4':
            video(path, original_audio)
    assert receipt['source']['same_vehicle_identity'] == 22
    photos = receipt['source']['photos_sha256']
    assert len(photos) == len(set(photos.values())) == receipt['source']['physical_photo_count_used']
    assert receipt['source']['interpolated_output_frame_count'] == 144
    assert receipt['raster_and_heldout_ground']['target_tyres_with_raster_edge_by_contact'] == 288
    assert receipt['raster_and_heldout_ground']['real_target_vs_heldout_source_contact_p95_px'] < 6.
    assert receipt['output']['protected_scene_rgb_mae_per_frame_p95'] < .02
    assert receipt['output']['H3_applied'] == (not preview)
    if not preview:
        native = receipt['native']
        assert native['fit']['rank'] == 3 and native['fit']['outside_context_cells_changed'] == 0
        calls = native['actual_native_calls']
        assert len(calls) == 4 and len({r['checkpoint_header_sha256'] for r in calls}) == 1
        for row in calls:
            assert row['checkpoint_disk_identity_unchanged'] and row['resident_processes_unchanged']
            assert not row['production_weight_written'] and row['worker_queue_submissions'] == 0
        assert native['native_pixels_changed_median'] > 0
        assert sum(x['affected_exterior_pixels'] for x in native['frame_changes']) == 0
    print(json.dumps({'verified': len(media), 'real_source_angles': len(photos), 'cpu_native_applied': not preview,
                      'time_and_original_audio': 'verified', 'contact_p95_px': receipt['raster_and_heldout_ground']['real_target_vs_heldout_source_contact_p95_px']}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview', action='store_true')
    verify(parser.parse_args().preview)

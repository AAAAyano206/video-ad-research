"""Recheck delivered media, original audio and scoped moving-model evidence."""
from __future__ import annotations
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]


def digest(path: Path) -> str:
    with path.open('rb') as file:
        return file_digest(file, 'sha256').hexdigest()


def run(*args: str | Path) -> bytes:
    return subprocess.check_output(list(map(str, args)), timeout=25)


def verify(require_source: bool) -> None:
    note = json.loads((OUT / 'moving-model-receipt.json').read_text())
    original = ROOT / note['original_h3_archived_source']
    if require_source or original.exists():
        assert digest(original) == note['original_h3_source_sha256']
    observation = note['observations']
    native = note['actual_native_h3']
    hypit = note['actual_hypit']
    audio = hypit['raw_receipt']['audio']['source_decoded_pcm_sha256']
    assert hypit['has_native_residual'] and hypit['protected_rgb_mae_perframe_p95'] < .02
    assert observation['objective_scoped_transfer_gate'] and observation['clipped_target_frames'] == 0
    assert observation['independent_camera_roadside_landmarks']['tree_intervals_right'] == 15
    assert observation['source_raster_target_contacts_count'] == 288 and observation['heldout_contact_distances_p95_px'] < 6.
    assert observation['source_old_red_area_before_after_pixel_frames'][1] == 0
    photo_hashes = observation['actual_photo_pose_degree_labels'].values()
    assert observation['physical_photo_count'] == len(set(photo_hashes)) == 9
    assert native['outside_target_changes'] == 0 and native['roadside_post_changes'] == 0
    assert native['isolated_rank_three']['rank'] == 3 and native['isolated_rank_three']['outside_context_cells_changed'] == 0
    for call in native['native_model_operations']:
        assert call['resident_processes_unchanged'] and call['checkpoint_disk_identity_unchanged']
        assert call['worker_queue_submissions'] == 0 and not call['production_weight_written']
    for name, expected in note['user_facing_media'].items():
        path = OUT / name
        assert digest(path) == expected, f'Artifact bytes changed: {name}'
        if path.suffix != '.mp4':
            continue
        streams = json.loads(run('ffprobe', '-v', 'error', '-show_streams', '-of', 'json', path))['streams']
        probe = next(s for s in streams if s['codec_type'] == 'video')
        assert probe['codec_name'] == 'h264' and probe['pix_fmt'] == 'yuv420p'
        assert int(probe['nb_frames']) == 144 and probe['avg_frame_rate'] == '24/1' and float(probe['duration']) == 6.
        pcm = run('ffmpeg', '-nostdin', '-v', 'error', '-i', path, '-map', '0:a:0',
                  '-ar', '48000', '-ac', '2', '-c:a', 'pcm_s16le', '-f', 's16le', '-')
        assert sha256(pcm).hexdigest() == audio
    print(json.dumps({'files_verified':len(note['user_facing_media']), 'photos_used':len(set(photo_hashes)),
                      'source_available':original.exists(), 'moving_model_technical_scope':True}, indent=2))


if __name__ == '__main__':
    parse = argparse.ArgumentParser()
    parse.add_argument('--require-source', action='store_true')
    verify(parse.parse_args().require_source)

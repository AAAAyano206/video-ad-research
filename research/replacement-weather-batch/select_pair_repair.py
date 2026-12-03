"""Replace only completed fog orders that failed the final pair-distinction screen."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time

from prepare import digest, dump, high
from verify_guides import GATE, pairwise, weather_strip


def require_movie(path, proof, pcm):
    if (not path.is_file() or digest(path) != proof['file_sha256'] or proof['decoded_frames'] != 144
            or proof['decoded_pcm_sha256'] != pcm):
        raise ValueError(f'The Hypit output no longer matches its registered picture and audio: {path.name}')
    return path


def read_result(work):
    return json.loads((work / 'result.json').read_text())


def select(baseline, correction, output):
    start = time.perf_counter()
    old, new = read_result(baseline), read_result(correction)
    expected = {row['id']: row for row in old['rows']}
    repair = {row['id']: row for row in new['rows']}
    failed_pairs = old['actual_decode_fog_pairwise']['failed_pairs']
    shared_failures = {key for _, a, b in failed_pairs for key in (a, b)
                       if expected[key]['model_vae_encode'] is None}
    old_master, new_master = old['master'], new['master']
    identities_match = old_master['file_sha256'] == new_master['file_sha256']
    if (not identities_match or old['original_master_sha256'] != new['original_master_sha256']
            or not old['production_processes_unchanged'] or not new['production_processes_unchanged']
            or old['new_text_to_video_calls'] or new['new_text_to_video_calls']
            or len(expected) != 100 or old['technical_pass_count'] != 100
            or not shared_failures or set(repair) != shared_failures):
        raise ValueError('Reprobe exactly the failed shared orders on the same master, using original H3 VAE.')
    for key, row in repair.items():
        if (not row['model_vae_encode'] or row['control']['controls_sha256'] != expected[key]['control']['controls_sha256']
                or not row['quality']['technical_pass'] or row['isolated_weights']['production_weight_written']):
            raise ValueError(f'A replacement did not preserve its original order or technical qualification: {key}.')
    pcm = old_master['decoded_pcm_sha256']
    require_movie(correction/'delivery/master.mp4', new_master, pcm)
    if output.exists():
        raise FileExistsError('Preserve each selection in a new directory.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.same-master-weather-', dir=output.parent) as staged:
        review = Path(staged) / 'selected'
        chosen = review / 'delivery'
        chosen.mkdir(parents=True)
        os.link(require_movie(baseline/'delivery/master.mp4', old_master, pcm), chosen/'master.mp4')
        rows, strips = [], []
        for key, original_row in expected.items():
            selected_row = repair.get(key, original_row)
            work = correction if key in repair else baseline
            proof = selected_row['hypit']
            if not re.fullmatch(r'mist-[a-z0-9-]+', key) or proof['file'] != f'{key}.mp4':
                raise ValueError('The selected filename does not match its order ID.')
            media = require_movie(work/'delivery'/proof['file'], proof, pcm)
            os.link(media, chosen/proof['file'])
            strips.append(weather_strip(high.read(media)))
            rows.append(selected_row)
        if len({row['hypit']['decoded_rgb_frames_sha256'] for row in rows}) != len(rows):
            raise ValueError('The repaired 100-order set contains duplicate pictures.')
        measured = pairwise(list(expected), strips)
        missing = [row for row in measured if row[0] < GATE]
        if len(missing) > len(failed_pairs):
            raise ValueError('Independent original-H3 re-encode made the batch distinction worse.')
        builds = {row['build_id']: row for row in (*old['hypit_builds'], *new['hypit_builds'])}
        summary = old | {
            'qualification_pass': not missing,
            'actual_decode_fog_pairwise': {'pairs': len(measured), 'passes': len(measured)-len(missing), 'required': GATE,
                                           'weakest_pairs': measured[:15], 'failed_pairs': missing},
            'shared_anchor_reuse': old['shared_anchor_reuse'] | {'verified_outputs': sum(
                row['model_vae_encode'] is None for row in rows)},
            'pair_repair': {'first_pass_pairs': old['actual_decode_fog_pairwise']['passes'],
                            'first_pass_failed_pairs': failed_pairs, 'first_pass_result_sha256': digest(baseline/'result.json'),
                            'same_master_corrected_result_sha256': digest(correction/'result.json'),
                            'direct_reroute_orders': list(repair), 'unchanged_outputs_byte_for_byte': len(rows)-len(repair),
                            'additional_model_reference_encodes': len(repair), 'additional_vae_decodes': len(repair),
                            'independent_run_wall_s': new['seconds'], 'selection_wall_s': time.perf_counter()-start},
            'hypit_builds': list(builds.values()), 'group_decode_transport': old['group_decode_transport']+new['group_decode_transport'],
            'rows': rows,
        }
        dump(review/'result.json', summary)
        review.replace(output)
    print(json.dumps({'qualification_pass': not missing, 'minimum_distinction': measured[0],
                      'failed_pairs': missing, 'direct_reroute_orders': list(repair)}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--correction', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    select(args.baseline.resolve(), args.correction.resolve(), args.out.resolve())

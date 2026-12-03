"""Select geographically distinct actual panoramas that also look distinct in the finished films."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
from pathlib import Path

import numpy as np

from review_panoramas import HERE, RUNTIME, extract, load, probe, sha

GATE=.10
VAE='minimax_h3_video_vae_int8_convrot.safetensors'


def roster(path):
    return [item['asset_id'] for item in load(path)]


def collect(work, planned):
    pilot=RUNTIME/'pano-mountain'
    audit=load(pilot/'summary.json')
    choice=load(pilot/'delivery/delivery.json')
    original=audit['original_master_sha256']
    master=choice['master']
    native=audit['native']
    probe(pilot/'delivery'/master['file'], master)
    movies={}
    for run in sorted((work/'npu-runs').glob('env-*')):
        path=run/'result.json'
        if not path.is_file():
            continue
        proof=load(path)
        if (proof['status'] != 'complete' or proof['original_master_sha256'] != original
                or proof['master']['file_sha256'] != master['file_sha256']
                or not proof['production_processes_unchanged'] or proof['new_text_to_video_calls'] != 0):
            raise ValueError(f'Finished run lacks the same frozen original H3 and production guard: {run.name}.')
        for order in proof['rows']:
            identity=order['control']['donor']['asset_id']
            if identity not in planned:
                continue
            proof_file=run/'delivery'/order['hypit']['file']
            if identity in movies:
                raise ValueError(f'A registered environment was dispatched twice: {identity}.')
            encode,decode=order['model_vae_encode'],order['model_vae_decode']
            if (order['hypit']['decoded_pcm_sha256'] != master['decoded_pcm_sha256']
                    or order['control']['source_sha256'] != original
                    or order['control']['donor']['license_id'] != 'CC0-1.0'
                    or encode['model'] != VAE or decode['model'] != VAE
                    or order['isolated_weights']['rank'] != 3 or order['isolated_weights']['production_weight_written']):
                raise ValueError(f'Clip lacks same-master audio, source license or isolated VAE operation: {identity}.')
            movies[identity]={'file':proof_file, 'receipt':order['hypit'], 'quality':order['quality'],
                              'source':order['control']['donor'],'source_result_sha256':sha(path),
                              'encode_seconds':encode['seconds'],'decode_seconds':decode['seconds']}
    if audited:=audit.get('actual_hypit_delivery'):
        protect=max(value['p95_frame_rgb_mae'] for value in audited['candidate_to_source_in_protected'].values())
        transfer=audited['candidate_to_guide']['median_frame_rgb_mae'] < .66*audited['source_to_guide']['median_frame_rgb_mae']
        identity=audit['controls']['donor']['asset_id']
        if identity in movies:
            raise ValueError('The separate original pilot would double count an environment order.')
        encode=native['encodes']['pano-fouriesburg']
        decode=native['decodes']['pano-fouriesburg-isolated']
        if (native['master_sha256'] != original or not native['resident_processes_unchanged']
                or native['variant_text_to_video_calls'] != 0 or encode['model'] != VAE or decode['model'] != VAE
                or choice['variant']['decoded_pcm_sha256'] != master['decoded_pcm_sha256']):
            raise ValueError('The original mountain pilot lacks its source H3 receipt or audio.')
        movies[identity]={'file':pilot/'delivery/replacement.mp4', 'receipt':choice['variant'],
                          'quality':{'technical_pass':protect <= 1.8 and transfer, 'measurements':audited},
                          'source':audit['controls']['donor'],'source_result_sha256':sha(pilot/'summary.json'),
                          'encode_seconds':encode['seconds'],'decode_seconds':decode['seconds']}
    for fingerprints in ('file_sha256','decoded_rgb_frames_sha256'):
        if len({movie['receipt'][fingerprints] for movie in movies.values()}) != len(movies):
            raise ValueError('Distinct geographic references produced duplicate finished videos.')
    return movies, master


def bounded_cover(edges, limit, priority):
    """Return a small vertex cover for the sparse weak-pair graph, if it fits."""
    if not edges:
        return []
    if not limit:
        return None
    counts={}
    for left,right in edges:
        counts[left]=counts.get(left,0)+1
        counts[right]=counts.get(right,0)+1
    head=max(counts,key=lambda key:(counts[key],priority[key]))
    pair=next(edge for edge in edges if head in edge)
    for key in sorted(pair,key=lambda key:(counts[key],priority[key]),reverse=True):
        rest=bounded_cover([edge for edge in edges if key not in edge],limit-1,priority)
        if rest is not None:
            return [key,*rest]
    return None


def select(work, output, partial):
    primary=roster(HERE/'panorama_bulk_recipes.json')
    supplement=roster(HERE/'panorama_supplement_recipes.json')
    assert len(primary)==len(set(primary))==100 and len(set(primary+supplement))==len(primary)+len(supplement)
    planned=primary+supplement
    movies,master=collect(work, set(planned))
    missing=sorted(set(planned)-set(movies))
    if missing and not partial:
        raise ValueError(f'{len(missing)} distinct registered landscape movies still lack a verified Hypit output.')
    quality={key for key,item in movies.items() if item['quality']['technical_pass']}

    def table(row):
        key,movie=row
        probe(movie['file'],movie['receipt'])
        frames=np.stack([np.asarray(extract(movie['file'],index))[44:134:2,44:540:2] for index in (8,72,134)])
        return key,frames.astype(np.int16)

    with ThreadPoolExecutor(max_workers=4) as pool:
        views=dict(pool.map(table,movies.items()))
    pairs={}
    for a,b in itertools.combinations(sorted(quality),2):
        shift=np.abs(views[a]-views[b]).sum(axis=-1) > 48
        pairs[a,b]=round(float(np.median(shift.mean(axis=(1,2)))),5)
    edges=[pair for pair,value in pairs.items() if value < GATE]
    priority={key:i for i,key in enumerate(planned)}
    maximum_removals=len(quality)-100
    cover=bounded_cover(edges,maximum_removals,priority) if maximum_removals>=0 else None
    selected=sorted(quality-set(cover),key=priority.get)[:100] if cover is not None else []
    selected_pairs=[value for key,value in pairs.items() if set(key).issubset(selected)]
    if selected and (len(selected)!=100 or len(selected_pairs)!=4950 or min(selected_pairs)<GATE):
        raise ValueError('The selected location set does not satisfy the actual video distinction checks.')
    proof={'planned_unique_places':len(planned),'actual_distinct_prepared_sources':len(movies),
           'actual_with_per_video_technical_pass':len(quality),'validated_research_cohort_clips':len(selected),
           'master':master,'new_text_to_video_calls':0,'production_processes_unchanged':True,
           'selected_vae_encode_task_seconds':round(sum(movies[key]['encode_seconds'] for key in selected),3),
           'selected_vae_decode_task_seconds':round(sum(movies[key]['decode_seconds'] for key in selected),3),
           'actual_weak_pairs':[{'a':a,'b':b,'median_changed_area':pairs[a,b]} for a,b in edges],
           'pair_metric':{'frames':[8,72,134],'per_channel_average_change_threshold':16,
                          'min_area':GATE,'roi':[44,44,540,134]},
           'verified_cohort_pairs':len(selected_pairs),'minimum_selected_median_changed_area':min(selected_pairs) if selected_pairs else None,
           'missing_actual_throughput':missing,'technical_rejections':sorted(set(movies)-quality),
           'locations_removed_after_pair_review':cover,'primary_locations_replaced':sorted(set(primary)-set(selected)) if selected else [],
           'supplemental_locations_kept':sorted(set(supplement)&set(selected)),
           'selected':[{'asset_id':key,'original_site':movies[key]['source'],'delivery':movies[key]['receipt'],
                        'source_result_sha256':movies[key]['source_result_sha256']} for key in selected],
           'limitations':'distant static photographic reference, narrow protected vehicle and road, independent commercial visual review pending'}
    output.mkdir(parents=True,exist_ok=True)
    (output/'environment-cohort.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2)+'\n')
    print({key:proof[key] for key in ('actual_distinct_prepared_sources','actual_with_per_video_technical_pass',
          'validated_research_cohort_clips','verified_cohort_pairs','minimum_selected_median_changed_area')})
    print('Missing source-backed files:',len(missing),'Actual weak pairs:',len(edges))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,default=RUNTIME/'environment-batches')
    cli.add_argument('--output',type=Path,default=RUNTIME/'environment-audit')
    cli.add_argument('--allow-partial',action='store_true')
    args=cli.parse_args()
    select(args.work,args.output,args.allow_partial)

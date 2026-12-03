"""Re-deliver every verified portrait repair through actual local Hypit."""
from pathlib import Path
import json
import shutil
import sys
import time

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'replacement-wheel'))
from run import delivery, digest, high, prepare_master

root=ROOT/'.runtime/remaining-delivery'
work=root/'person-repair/final-hypit'
prepared=root/'person-repair/final-batch'
audit=root/'person-audit/results.json'

def load(path):
    return json.loads(path.read_text())


def dump(path, obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(path)


def jobs():
    for lane in (2,4):
        for group in load(root/f'person-worker-{lane}-roster.json')['groups']:
            name=group['name']
            for low in range(0,len(group['identities']),6):
                yield name+f'-r{1+low//6}', name, group['identities'][low:low+6]
    yield 'pilot-repairs', 'pilots', ['passenger-e','passenger-f']


def check_source(path, row, master):
    report=load(path)
    evidence=report['original_provenance']
    candidate=Path(report['B-face-and-collar']['path'])
    guards=report['B-face-and-collar']['protected_regions']
    original=Path(report['stages']['before'])
    if (digest(candidate)!=report['B-face-and-collar']['file_sha256']
            or digest(original)!=evidence['original_hypit_delivery']['file_sha256']
            or evidence['original_hypit_master']['file_sha256']!=master['file_sha256']
            or report['id']!=row or evidence['original_isolated_weights']['rank']!=3
            or evidence['original_isolated_weights']['production_weight_written']
            or any(record['pixels_changed_before_encoding'] for record in guards.values())):
        raise ValueError(f'Portrait source, protection, or actual Hypit chain was changed: {row}.')
    closeness=report['opaque_face_RGB_MAE_against_isolated_original_VAE_before_A_B']
    if closeness[-1]>=closeness[0]:
        raise ValueError(f'Fixed rule did not improve the original isolated face: {row}.')
    return candidate, report


def control_path(key):
    if key in ('passenger-e','passenger-f'):
        return root/'person-synthetic'/key/'controls.npz'
    return root/'person-synthetic/bulk-controls'/key/'controls.npz'


def probe_delivery(image, key, before, master_image, expected):
    controls=control_path(key)
    if not controls.is_file():
        matches=[x for x in (root/'person-synthetic').glob('**/controls.npz') if digest(x)==expected]
        if len(matches)!=1:
            raise ValueError(f'Cannot identify registered guard masks: {key}.')
        controls=matches[0]
    if digest(controls)!=expected:
        raise ValueError(f'Guard mask inputs were changed after the source run: {key}.')
    recorded={}
    decoded=high.read(image)
    stage=high.read(before)
    error=[np.abs(decoded.astype(np.int16)-video).mean(axis=-1) for video in (stage,master_image)]
    with np.load(controls) as archive:
        for tag in archive.files:
            if tag.startswith('guard_'):
                valid=archive[tag]>0
                values=[[plane[guard].mean() for plane,guard in zip(difference,valid,strict=True) if guard.any()]
                        for difference in error]
                recorded[tag]=[round(float(np.percentile(score,95)),4) for score in values]
    return recorded


def build_one(name, group_name, keys, master, master_staged, sound, base):
    marker=work/'verified'/f'{name}.json'
    if marker.is_file():
        saved=load(marker)
        if [record['id'] for record in saved['rows']]!=keys:
            raise ValueError(f'Redelivery roster changed: {name}.')
        for record in saved['rows']:
            if digest(work/'delivery'/record['delivery']['file'])!=record['delivery']['file_sha256']:
                raise ValueError(f'Existing repaired delivery does not match its verified receipt: {name}.')
        return saved
    receipts={key:prepared/group_name/key/'repair-receipt.json' for key in keys}
    if not all(path.is_file() for path in receipts.values()):
        return None
    pairs={key:check_source(receipts[key],key,master) for key in keys}
    candidates={key:value[0] for key,value in pairs.items()}
    ffmpeg,ffprobe=(shutil.which(tool) for tool in ('ffmpeg','ffprobe'))
    run=delivery.group_build(work/'hypit',name,candidates,{key:digest(path) for key,path in candidates.items()},
                             ffmpeg,ffprobe,2,1,sound,master_staged['master_frame_hashes'])
    built={row['id']:row for row in run['outputs']}
    rows=[]
    for key in keys:
        row=built[key]
        _,report=pairs[key]
        artifact=delivery.verified_output(work/'hypit'/run['run'],row)
        stash=work/'delivery'/row['file']
        shutil.copyfile(artifact,stash)
        old=Path(report['stages']['before'])
        guard=probe_delivery(stash,key,old,base,report['original_provenance']['original_control_sha256'])
        checks={'original_pcm_preserved':row['decoded_pcm_sha256']==master['decoded_pcm_sha256'],
                'full_clock_changed_picture':row['decoded_frames']==row['changed_frames_vs_master']==144,
                'original_protected_regions_p95_max_1_8':max(value[1] for value in guard.values())<=1.8}
        rows.append({'id':key,'repair_receipt_sha256':digest(receipts[key]),'actual_mp4':str(stash),
                     'delivery':row,'protected_regions_p95_vs_previous_and_original':guard,
                     'for_original_edit':report['original_provenance']['original_hypit_delivery'],
                     'face_blank_seat_luma_correlation_before_and_after':report['opaque_face_seat_residue_highpass_luma_correlation'][1::2],
                     'face_RGB_MAE_to_original_isolated_VAE_before_and_after':report['opaque_face_RGB_MAE_against_isolated_original_VAE_before_A_B'][::2],
                     'collar_p90_before_and_after':report['collar_luma_p90_before_A_B_0_to_255_median_over_timeline'][::2],
                     'technical_checks':checks,'technical_pass':all(checks.values())})
    proof={'hypit':run['build'],'rows':rows}
    dump(marker,proof)
    print(name,len(rows),sum(row['technical_pass'] for row in rows),flush=True)
    return proof


def main():
    cv2.setNumThreads(2)
    source=load(audit)['source_master']
    original=(Path(source['actual_original_mp4']),source['file_sha256'])
    for folder in ('delivery','verified'):
        (work/folder).mkdir(parents=True,exist_ok=True)
    _,master_build,sound=prepare_master(work,original)
    master=[row for row in master_build['outputs'] if row['id']=='master'][0]
    path=delivery.verified_output(work/'hypit'/master_build['run'],master)
    shown=work/'delivery'/master['file']
    shutil.copyfile(path,shown)
    base=high.read(shown).astype(np.int16)
    stop=time.monotonic()+5400
    plan=list(jobs())
    finished={}
    while time.monotonic()<stop:
        for name,group,keys in plan:
            if name not in finished:
                row=build_one(name,group,keys,master,master_build,sound,base)
                if row is not None:
                    finished[name]=row
        flat=[row for done in finished.values() for row in done['rows']]
        if len(flat)!=len({row['delivery']['decoded_rgb_frames_sha256'] for row in flat}):
            raise ValueError('Some repaired deliveries have duplicate whole decoded pictures.')
        proof={'complete':len(finished)==len(plan),'redelivered':len(flat),'technical_pass_count':sum(row['technical_pass'] for row in flat),
               'new_VAE_encodes':0,'new_VAE_decodes':0,'new_T2V_calls':0,'master':master,
               'master_path':str(shown),'groups':[done['hypit'] for done in finished.values()], 'rows':flat}
        dump(work/'review.json',proof)
        if proof['complete']:
            if len(flat)!=100:
                raise ValueError('The completed frozen repair roster did not contain 100 different clips.')
            print('Final repair delivery:',proof['redelivered'],proof['technical_pass_count'],flush=True)
            return
        time.sleep(4)
    raise SystemExit('Timed out waiting for the verified local portrait patches.')

if __name__=='__main__':
    main()

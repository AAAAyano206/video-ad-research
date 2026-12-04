"""Two timing-strength orders on one authenticated, already decoded H3 brake carrier."""
import json
import sys
import time

import cv2
import numpy as np

import moving_brake as brake


PAIRED = {'first_soft_second_strong':(.83,1.10), 'first_strong_second_soft':(1.10,.83)}


def main():
    cv2.setNumThreads(1)
    clock = time.monotonic()
    work=brake.WORK
    summary=brake.exp.read(work/'wet-transfer/summary.json')
    if not summary["numeric_pass"]:
        raise ValueError("Only reuse the passed transfer carrier")
    carrier_path=work/'wet-transfer-improved-before-hypit.mp4'
    verified=summary['actual_hypit']['outputs']['improved']['original_input_sha256']
    if brake.exp.digest(carrier_path)!=verified:
        raise ValueError("Source carrier differs from the stock VAE/Hypit transfer")
    with brake.close_new_hypit_projects(work):
        raw,fg,guard,mother,sound,_=brake.load_inputs(work)
        controls=brake.build_guides(raw,fg,guard)
        support=(controls['scope']>.022)&(~controls['guard'])
        carrier=brake.exp.high.read(carrier_path)
        delta=carrier.astype(np.float32)-raw
        own={}
        for key,gain in PAIRED.items():
            scalar=np.where(brake.CLOCK<2.8,gain[0],gain[1]).astype(np.float32)
            amended=np.rint(np.clip(raw+delta*scalar[:,None,None,None],0,255)).astype(np.uint8)
            amended[~support]=raw[~support]
            own[key]=amended
        prepare_elapsed=round(time.monotonic()-clock,3)
        folder,manifest=brake.exp.perform_hypit(work,*own.values(),(brake.MASTER,brake.SHA),
                                             mother,sound,'warm-intensity-orders')
    ground=brake.exp.high.read(folder/'master.mp4')
    ref=np.asarray(summary['results']['series']['lens_luma'])
    windows=[(brake.CLOCK>=b)&(brake.CLOCK<=c)&(controls['power']>.91) for _,b,c,_ in brake.WINDOWS]
    relative={}
    for (name,strength),clip in zip(PAIRED.items(),('improved','ab'),strict=True):
        actual=brake.exp.high.read(folder/f'{clip}.mp4')
        scores=brake.metric(ground,actual,ground,raw,own[name],controls)
        candidate=np.asarray(scores['series']['lens_luma'])
        phase_ratio=[float(np.median(candidate[mask]/np.maximum(ref[mask],.01))) for mask in windows]
        expected_change=[q<.96 if target<1 else q>1.03 for q,target in zip(phase_ratio,strength,strict=True)]
        relative[name]={'strength':strength,'file':f'{clip}.mp4','ratio_vs_wet_transfer':phase_ratio,
                        'phase_change_matches':expected_change,'measurements':scores,
                        'gate':all(expected_change) and all(scores['strict_gates'].values()) and all(scores['new_transfer_checks'].values())}
    completed={'zero_new_model_jobs':True,'original_brake_carrier_sha256':verified,
               'hypit':manifest,'prior_composition_and_authentication_wall_s':prepare_elapsed,
               'end_to_end_wall_s':round(time.monotonic()-clock,3),'orders':relative}
    brake.exp.dump(folder/'summary.json',completed)
    print(json.dumps({k:(val['ratio_vs_wet_transfer'],val['gate']) for k,val in relative.items()}),flush=True)


if __name__=='__main__':
    main()

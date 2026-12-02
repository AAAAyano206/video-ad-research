"""Add two native FL2VA VAE anchors to the isolated paint sampler."""
from __future__ import annotations

import base64
import fcntl
import json
import os
from pathlib import Path


def guided_process(payload):
    # Existing bounded queue transport and recovery are loaded into the same
    # namespace before this adapter. Each group has its own cache and task key.
    original_workflow = workflow
    previous_work = globals()['WORK']
    root = Path.home()/'work/h3-showcase-guided-paint'
    strengths = {.88, 1.}
    worker = int(payload['worker'])
    lora_strength = float(payload['lora_strength'])
    if worker not in (2, 3) or lora_strength not in strengths:
        raise ValueError('The showcase uses only idle research workers 2 and 3 and two weight levels')
    with_guide = bool(payload['anchors'])
    images = [base64.b64decode(x,validate=True) for x in payload['anchors']]
    if with_guide and (len(images)!=2 or any(not d.startswith(b'\211PNG\r\n\032\n') or len(d)>700000 for d in images)):
        raise ValueError('Expected two bounded lossless source anchors')
    anchor_hash = [sha(x) for x in images]
    actual_prompt = payload['prompt']
    guide_config = {'anchors_sha256': anchor_hash,'lora_strength':lora_strength,'physical_anchors':with_guide,
                    'keyframe_pixel_indices':[0,157] if with_guide else []}
    trial_key = sha(json.dumps(guide_config,sort_keys=True).encode())[:20]
    # The suffix is only the transport cache key. It is removed before the
    # real H3 prompt is rendered, allowing the same text and seed in all arms.
    inject = actual_prompt+'\n[transport-id '+trial_key+']'
    state = {'worker':worker,'seed':int(payload['seed']),'skipped_sigmas':int(payload['skip']),
             'latent_sha256':sha(base64.b64decode(payload['latent'],validate=True)),
             'mask_sha256':sha(base64.b64decode(payload['mask'],validate=True)),'prompt':inject}
    task = sha(json.dumps(state,sort_keys=True).encode())[:24]
    names = [f'h3-showcase-{task}-{side}.png' for side in ('first','last')] if with_guide else []
    folder = root/task
    folder.mkdir(parents=True,exist_ok=True,mode=0o700)

    def conditioned(task_id, latent_name, mask_name, prompt, seed, skip):
        if task_id!=task or prompt!=inject:
            raise ValueError('Adapter cache binding changed')
        graph, template_sha = original_workflow(task_id,latent_name,mask_name,actual_prompt,seed,skip)
        if with_guide:
            graph['40'] = node('LoadImage',image=names[0])
            graph['41'] = node('LoadImage',image=names[1])
            graph['7']['inputs'].update(first_frame=['40',0],last_frame=['41',0])
        graph['6']['inputs']['strength_model'] = lora_strength
        return graph,template_sha

    with (folder/'guide-lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        staged = []
        output = None
        globals()['WORK'] = root
        globals()['workflow'] = conditioned
        try:
            if not (folder/'receipt.json').exists():
                for name,data in zip(names,images,strict=True):
                    remote = DEPLOY/f'instances/worker-{worker}/input'/name
                    if remote.exists():
                        if sha(remote.read_bytes())!=sha(data):
                            raise ValueError('A staged image does not match this task')
                    else:
                        local = folder/name
                        atomic(local,data)
                        os.link(local,remote)
                    staged.append(remote)
            output = process(payload | {'prompt':inject})
            output['receipt']['prompt'] = actual_prompt
            output['receipt']['guidance'] = guide_config
            return output
        finally:
            if output is not None or not (folder/'started.json').exists():
                for remote in staged:
                    remote.unlink(missing_ok=True)
            globals()['WORK'] = previous_work
            globals()['workflow'] = original_workflow

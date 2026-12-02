"""Run an isolated stock-node H3 FL2VA masked-latent research graph."""
from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import struct
import time
from urllib import error, parse, request

DEPLOY = Path.home() / 'work/minimax-h3-deployment'
WORK = Path.home() / 'work/h3-studio-masked-paint'
MODEL = 'minimax_h3_fl2va_int8_convrot.safetensors'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, value):
    temporary = path.with_suffix(path.suffix + '.part')
    temporary.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())
    temporary.replace(path)


def process_ids():
    return [(DEPLOY/'runtime'/f'worker-{i}.pid').read_text().strip() for i in range(1, 5)]


def model_metadata(name):
    for base in (DEPLOY/'ComfyUI/models', Path.home()/'work/obs-kd-huabei3/ComfyUI/models'):
        for category in ('diffusion_models', 'unet'):
            model = base/category/name
            if not model.is_file():
                continue
            with model.open('rb') as stream:
                n = struct.unpack('<Q', stream.read(8))[0]
                if n > 32 * 1024 * 1024:
                    raise ValueError('Unexpected checkpoint header length')
                raw = stream.read(n)
            index = json.loads(raw)
            shapes = {key: index[key]['shape'] for key in sorted(index)
                      if any(token in key for token in ('patchify_proj.weight', 'blocks.0.adaln_proj.linear.weight'))}
            return {'filename': name, 'bytes': model.stat().st_size, 'header_sha256': sha(raw), 'selected_shapes': shapes}
    return {'filename': name, 'header_read': False}


def client(worker):
    base = f'http://127.0.0.1:{8187+worker}'

    def get(route, body=None, *, binary=False):
        encoded = None if body is None else json.dumps(body).encode()
        req = request.Request(base+route, data=encoded, headers={'Content-Type': 'application/json'})
        try:
            with request.urlopen(req, timeout=45) as reply:
                return reply.read() if binary else json.load(reply)
        except error.HTTPError as exc:
            raise RuntimeError(f'{route} returned {exc.code}: {exc.read().decode(errors="replace")[:2600]}') from exc
    return get


def node(kind, **args):
    return {'class_type': kind, 'inputs': args}


def workflow(task, latent_name, mask_name, prompt, seed, skip):
    base_file = DEPLOY/'h3_bridge/base_workflow.json'
    template = base_file.read_bytes()
    base = json.loads(template)['prompt']
    active = {i: base[i] for i in ('1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '15', '16')}
    active['1']['inputs']['unet_name'] = MODEL
    active['7']['inputs'].update(prompt=prompt, width=384, height=256, length=144)
    active['8']['inputs']['noise_seed'] = seed
    active['10']['inputs'].update(steps=4, denoise=1.0)
    active['12']['inputs'].update(latent_image=['28',0], sigmas=['29',1])
    active['13']['inputs']['samples'] = ['30',0]
    active['15']['inputs'] = {'images': ['31',0], 'fps': 24, 'bit_depth': 8}
    active['16']['inputs'].update(filename_prefix=f'h3-paint-mask-ab/{task}/raw', format='mp4', codec='h264')
    active.update({
        '20': node('LoadLatent', latent=latent_name),
        '21': node('LoadVideo', file=mask_name),
        '22': node('GetVideoComponents', video=['21',0]),
        '23': node('ImageToMask', image=['22',0], channel='red'),
        '24': node('SetLatentNoiseMask', samples=['20',0], mask=['23',0]),
        '25': node('LTXVSeparateAVLatent', av_latent=['7',1]),
        '26': node('SolidMask', value=0.0, width=263, height=2),
        '27': node('SetLatentNoiseMask', samples=['25',1], mask=['26',0]),
        '28': node('LTXVConcatAVLatent', video_latent=['24',0], audio_latent=['27',0]),
        '29': node('SplitSigmas', sigmas=['10',0], step=skip),
        '30': node('LTXVSeparateAVLatent', av_latent=['12',0]),
        '31': node('ImageFromBatch', image=['13',0], batch_index=0, length=144),
        '32': node('SaveLatent', samples=['30',0], filename_prefix=f'h3-paint-mask-ab/{task}/video'),
        '33': node('SaveLatent', samples=['30',1], filename_prefix=f'h3-paint-mask-ab/{task}/empty-audio'),
    })
    return active, sha(template)


def locate_prior(get, task):
    queue = get('/queue')
    history = get('/history?max_items=100')
    rows = queue['queue_running'] + queue['queue_pending'] + [value['prompt'] for value in history.values()]
    found = {row[1] for row in rows if isinstance(row, list) and len(row) > 3
             and isinstance(row[3], dict) and row[3].get('h3_paint_mask_task') == task}
    if len(found) != 1:
        raise RuntimeError(f'Submission outcome uncertain for {task}; found {len(found)} graph IDs and will not submit again blindly.')
    return found.pop()


def output_file(get, done, node_id, task, suffix):
    groups = done['outputs'][node_id]
    records = [entry for group in groups.values() if isinstance(group, list) for entry in group
               if isinstance(entry, dict) and str(entry.get('filename', '')).endswith(suffix)]
    if len(records) != 1 or records[0]['subfolder'] != f'h3-paint-mask-ab/{task}':
        raise ValueError(f'Unexpected output path for node {node_id}')
    entry = records[0]
    query = parse.urlencode({key: entry[key] for key in ('filename','subfolder','type')})
    return get('/view?' + query, binary=True)


def process(payload):
    worker = int(payload['worker'])
    if worker not in (2, 3):
        raise ValueError('Only the idle research workers 2 and 3 are eligible')
    skip = int(payload['skip'])
    if skip not in (1,2):
        raise ValueError('Expected the two controlled sigma tails')
    latent = base64.b64decode(payload['latent'], validate=True)
    mask = base64.b64decode(payload['mask'], validate=True)
    state = {'worker': worker,'seed': int(payload['seed']),'skipped_sigmas': skip,
             'latent_sha256': sha(latent),'mask_sha256': sha(mask),'prompt': payload['prompt']}
    task = sha(json.dumps(state,sort_keys=True).encode())[:24]
    folder = WORK/task
    folder.mkdir(parents=True,exist_ok=True,mode=0o700)
    get = client(worker)
    asset_names = ((f'paint-mask-ab-{task}.latent', latent), (f'paint-mask-ab-{task}.mkv', mask))
    graph, template_sha = workflow(task, asset_names[0][0], asset_names[1][0], state['prompt'], state['seed'], skip)
    receipt = folder/'receipt.json'
    output_paths = {'video':folder/'hero.mp4','latent':folder/'edited.latent','audio_latent':folder/'audio.latent'}
    with (folder/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if receipt.is_file():
            result=json.loads(receipt.read_text())
            assets={name:path.read_bytes() for name,path in output_paths.items()}
            if any(sha(data) != result['output_sha256'][name] for name,data in assets.items()):
                raise ValueError('Research cache contents do not match the receipt')
            return {'receipt':result, 'assets':{key:base64.b64encode(data).decode() for key,data in assets.items()}}
        status_file=folder/'started.json'
        id_file=folder/'graph.json'
        staged=[]
        finished = False
        try:
            for name,data in asset_names:
                target=DEPLOY/f'instances/worker-{worker}/input'/name
                if target.exists():
                    if sha(target.read_bytes())!=sha(data):
                        raise ValueError('Unexpected content in research staging path')
                else:
                    local=folder/name
                    atomic(local,data)
                    os.link(local,target)
                staged.append(target)
            if id_file.exists():
                graph_id=json.loads(id_file.read_text())['id']
            elif status_file.exists():
                graph_id=locate_prior(get,task)
                atomic(id_file,{'id':graph_id})
            else:
                queue=get('/queue')
                if queue['queue_running'] or queue['queue_pending']:
                    raise RuntimeError(f'Research worker {worker} is not idle; no submission made')
                atomic(status_file,{'epoch':time.time(),'pids':process_ids()})
                graph_id=get('/prompt',{'prompt':graph,'extra_data':{'h3_paint_mask_task':task},
                                        'client_id':f'h3-paint-mask-{task}','number':1000000000})['prompt_id']
                atomic(id_file,{'id':graph_id})
            timing=json.loads(status_file.read_text())
            deadline=time.monotonic()+190
            while time.monotonic()<deadline:
                done=get(f'/history/{graph_id}').get(graph_id)
                if done:
                    break
                time.sleep(1.35)
            else:
                raise TimeoutError(f'Research graph {graph_id} is still pending; existing id saved for resume')
            finished = True
            if not done['status']['completed']:
                details=[{key:row.get(key) for key in ('node_id','node_type','exception_type','exception_message')}
                         for kind,row in done['status']['messages'] if kind=='execution_error']
                message={'status':'error','prompt_id':graph_id,'errors':details,'graph':graph,**state,
                         'seconds':round(time.time()-timing['epoch'],3)}
                atomic(folder/'error.json',message)
                return {'receipt':message,'assets':{}}
            assets={'video':output_file(get,done,'16',task,'.mp4'),
                    'latent':output_file(get,done,'32',task,'.latent'),
                    'audio_latent':output_file(get,done,'33',task,'.latent')}
            for key,data in assets.items():
                atomic(output_paths[key],data)
            result={'status':'ok','prompt_id':graph_id,'checkpoint':model_metadata(MODEL),
                    'graph':graph,'base_workflow_sha256':template_sha,
                    'processes_unchanged':timing['pids']==process_ids(),
                    'seconds':round(time.time()-timing['epoch'],3),'stock_scheduler':'4-step beta tail',
                    'actual_main_model_steps':4-skip,'output_sha256':{key:sha(data) for key,data in assets.items()},
                    'clock':{'fps':24,'delivered_video_frames':144,'aligned_internal_frames':158,'shape_padded_audio':[1,32,2,263]},
                    'h3_full_video_regenerations':0,'h3_masked_dit_runs':1,**state}
            atomic(receipt,result)
            return {'receipt':result,'assets':{key:base64.b64encode(data).decode() for key,data in assets.items()}}
        finally:
            # An unresolved POST or pending graph still needs its own inputs.
            if finished or not status_file.exists():
                for target in staged:
                    target.unlink(missing_ok=True)

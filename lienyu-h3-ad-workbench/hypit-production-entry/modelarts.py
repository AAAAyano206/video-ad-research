"""Exercise a confirmed-submit restart against the original ModelArts H3 service."""
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

ROOT = Path(os.environ['H3_EXPERIMENT_BASE'])
STATE = ROOT / 'state'
R2 = ROOT.parent / 'lienyu-h3-ad-workbench/r2'
R3 = ROOT.parent / 'r3-paint-23101-09'
os.environ.update(R3_STATE=str(STATE), R3_PACKAGE_ROOT=str(ROOT / 'packages'),
                  R3_CONFIG=str(R3 / 'experiment.json'), R3_R2_CODE=str(R2))
sys.path.insert(0, str(R3 / 'code'))
from h3_runs import R3Host
from vehicle_edit_lab.conditioning import open_package, prepare_package, verify_replay_package
from vehicle_edit_lab.files import read_json, require, sha256, write_json

REQUEST = ROOT / 'request.json'
PORT = 'http://127.0.0.1:8192'
OUTPUT = STATE / 'output'


def event(who, action, **values):
    with (STATE / 'events.jsonl').open('a') as log:
        log.write(json.dumps(dict(worker=who, event=action, time=time.time(), pid=os.getpid(), **values))+'\n')
        log.flush()
        os.fsync(log.fileno())


def execute(who, acquired=None, waiting=None, change=False):
    req = read_json(REQUEST)
    if change:
        req['selection']['alpha'] += 0.25
    direction = R2 / 'assets/color.safetensors'
    root = ROOT / 'packages'
    _, base = open_package(root, req['source_package'])
    require(sha256(direction) == req['direction_sha256'], 'unexpected color direction')
    require([s['shot'] for s in req['shots'] if s['impact']] == req['expected_impacted'], 'dependency mismatch')
    weight = (ROOT/'model.sha256').read_text().strip()
    require(len(weight)==64 and all(c in '0123456789abcdef' for c in weight), 'unverified model weights')
    ident = {k:v for k,v in req.items() if k != 'request_id'}
    ident.update(model_weight_sha256=weight, base_payloads=base['files'],
                 graph_builder_sha256=sha256(ROOT/'scripts/run_h3.py'),
                 edit_code_sha256=sha256(R2/'vendor/vehicle_edit_lab/conditioning.py'))
    key = hashlib.sha256(json.dumps(ident,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    with (STATE / (req['request_id']+'.lock')).open('a') as lock:
        event(who, 'request_lock_enter', content_key=key)
        if waiting is not None and who=='retry':
            waiting.set()
        fcntl.flock(lock,fcntl.LOCK_EX)
        event(who,'lock_acquired')
        if acquired is not None:
            acquired.set()
        binding=STATE/(req['request_id']+'.json')
        if binding.exists():
            require(read_json(binding)['key']==key,'business request id already bound to different content')
        else:
            write_json(binding,dict(key=key,identity=ident))
        if (OUTPUT/'receipt.json').is_file():
            rec=read_json(OUTPUT/'receipt.json')
            require(rec['content_key']==key and rec['video_sha256']==sha256(OUTPUT/'video.mp4'), 'cached media drift')
            event(who,'cache_hit',prompt_id=rec['prompt_id'])
            return
        host=R3Host(PORT)
        name='entry-closing-12104-'+key[:12]
        spec=dict(id=name, package=name, seed=req['seed'], base_package=req['source_package'],variant='A1',
                  settings={**{k:req[k] for k in ('duration','width','height','steps')},'reference_model':False},
                  attribute_id=req['selection']['attribute'])
        if not (root/name/'manifest.json').exists():
            prepare_package(root,spec,direction,req['selection']['alpha'],'t000000')
        manifest=verify_replay_package(root,spec)
        require(manifest['vehicle_edit_lab']['alpha']==req['selection']['alpha'],'cached strength mismatch')
        graph=host.graph(name,name,req['seed'],spec['settings'])
        nodes=graph['prompt']
        require(nodes['7']['class_type']=='LienyuH3LoadConditionPackage' and nodes['8']['class_type']=='LienyuH3ReplayInitialNoise','wrong replay nodes')
        require(req['model'] in json.dumps(nodes) and not any('prompt' in n['inputs'] or 'TextEncode' in n['class_type'] for n in nodes.values()),'incorrect model or text graph')
        reqfile=OUTPUT/'request.json'
        submission=OUTPUT/'submission.json'
        if reqfile.exists():
            require(read_json(reqfile)==graph and submission.exists(),'submission outcome unknown, inspect original service history')
            event(who,'resumed_confirmed',prompt_id=read_json(submission)['prompt_id'])
        else:
            write_json(reqfile,graph)
            if who=='first':
                require(waiting.wait(timeout=120),'duplicate request did not reach lock')
            response=host.runner.req(PORT+'/prompt',graph)
            prompt_id=response['prompt_id']
            write_json(submission,dict(prompt_id=prompt_id,timestamp=time.time()))
            event(who,'remote_submit_confirmed',prompt_id=prompt_id)
            if who=='first':
                event(who,'injected_exit_after_confirmation',code=75)
                os._exit(75)
        result=host.execute(OUTPUT,spec,name,extra={'content_key':key,'model_weight_sha256':weight,'alpha':req['selection']['alpha']})
        event(who,'completed',prompt_id=result['prompt_id'])


def main():
    STATE.mkdir(exist_ok=True)
    if (STATE/'trial.json').exists():
        execute('verified_warm')
        return
    require(not (STATE/'events.jsonl').exists(), 'existing partial trial: inspect persistent events and resume confirmed request explicitly')
    ctx=multiprocessing.get_context('fork')
    acquired,waiting=ctx.Event(),ctx.Event()
    first=ctx.Process(target=execute,args=('first',acquired,waiting))
    first.start()
    require(acquired.wait(90),'first worker did not reach lock')
    retry=ctx.Process(target=execute,args=('retry',None,waiting))
    retry.start()
    first.join(180);retry.join(1250)
    require((first.exitcode,retry.exitcode)==(75,0),'unexpected worker results')
    execute('warm')
    try:
        execute('collision',change=True)
    except ValueError as exc:
        require('already bound to different content' in str(exc),'unexpected conflict')
        event('collision','rejected')
    else:
        raise ValueError('same business request with altered content was accepted')
    events=[json.loads(line) for line in (STATE/'events.jsonl').read_text().splitlines()]
    pids={e['prompt_id'] for e in events if e.get('prompt_id')}
    require(len(pids)==1 and sum(e['event']=='remote_submit_confirmed' for e in events)==1,'repeated H3 submission')
    write_json(STATE/'trial.json',dict(branch='one changed closing shot',unique_confirmed_submissions=len(pids),injected_exit=first.exitcode,
               recovered=retry.exitcode==0,confirmations=list(pids),warm_additional_submissions=0,conflict_rejected=True,
               overlapping_lock_requests=next(e['time'] for e in events if e['worker']=='retry' and e['event']=='request_lock_enter')<next(e['time'] for e in events if e['event']=='injected_exit_after_confirmation'),
               model_weight_sha256=(ROOT/'model.sha256').read_text().strip(),events=events))


if __name__=='__main__':
    main()

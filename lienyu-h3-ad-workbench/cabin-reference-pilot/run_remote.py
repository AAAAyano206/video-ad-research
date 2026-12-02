"""Run four small paired first-frame graphs on an idle, already running H3 service."""
import base64
import hashlib
import json
import sys
import time
import uuid
from pathlib import Path
from urllib import parse, request

BASE = Path(__file__).resolve().parent
DEPLOY = Path.home() / 'work/minimax-h3-deployment'
sys.path.insert(0, str(DEPLOY/'h3_bridge'))
from bridge import make_workflow, validate
from conditioning import stage_assets, prepare_assets

PORT = 8190
URL = f'http://127.0.0.1:{PORT}'
NAMESPACE = 'research-cabin-first-frame-20261202'
DESIGN = json.loads((BASE/'design.json').read_text())
RESULTS = BASE/'results'


def atomic(path, value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(path)


def http(path, data=None):
    req = request.Request(URL+path, None if data is None else json.dumps(data).encode(),
                          {'Content-Type':'application/json'})
    with request.urlopen(req, timeout=30) as fh:
        return fh.read()


def api(path, data=None):
    return json.loads(http(path,data))


def workers():
    return [(DEPLOY/'runtime'/f'worker-{i}.pid').read_text().strip() for i in range(1,5)]


def generate(seed,arm):
    key = f'{seed}-{arm}'
    output = RESULTS/key
    output.mkdir(parents=True,exist_ok=True)
    receipt = output/'receipt.json'
    media = output/'video.mp4'
    if receipt.exists():
        record=json.loads(receipt.read_text())
        assert hashlib.sha256(media.read_bytes()).hexdigest()==record['video_sha256']
        return record
    first = (BASE/'inputs'/f'{key}.png').read_bytes()
    first_sha = hashlib.sha256(first).hexdigest()
    assert first_sha==DESIGN['references'][key]['sha256']
    task = uuid.uuid5(uuid.NAMESPACE_URL,NAMESPACE+'/'+key).hex
    staging = BASE/'staged'/key
    staging.mkdir(parents=True,exist_ok=True)
    body = {'model':'MiniMax-H3','content':[{'type':'text','text':DESIGN['common']+' '+DESIGN['arms'][arm]},
                {'type':'image_url','role':'first_frame','image_url':{'url':'data:image/png;base64,'+base64.b64encode(first).decode()}}],
                'duration':6,'ratio':'16:9','resolution':'native','local_options':{'preset':'custom','ratio':'16:9',
                        'width':384,'height':256,'seed':str(seed),'steps':4}}
    spec=validate(body)
    staged=stage_assets(spec['assets'],staging)
    spec['assets']=prepare_assets(staged,staging,DEPLOY/'instances/worker-3/input',scope=task)
    g=make_workflow(spec,key)
    assert g['prompt']['7']['inputs']['first_frame']==['19',0]
    g['prompt']['16']['inputs']['filename_prefix']=NAMESPACE+'/'+key
    g['number']=1_000_000_000
    submitted=output/'submitted.json'
    if not submitted.exists():
        for i in range(100):
            queue=api('/queue')
            if not queue['queue_running'] and not queue['queue_pending']:break
            time.sleep(2)
        else:raise TimeoutError('No idle queue')
        now=time.time();job=api('/prompt',g)['prompt_id']
        atomic(submitted,{'job':job,'submit_epoch':now,'empty_queue_observed':True})
        print(key, 'submitted',flush=True)
    state=json.loads(submitted.read_text())
    job=state['job']
    for i in range(260):
        h=api('/history/'+job).get(job)
        if h:
            if not h['status']['completed']:raise RuntimeError(h['status'])
            break
        time.sleep(1)
    else:raise TimeoutError(job)
    assert h['prompt'][2]['7']['inputs']['first_frame']==['19',0]
    videos=[v for a in h['outputs']['16'].values() if isinstance(a,list) for v in a
            if isinstance(v,dict) and v.get('filename','').endswith('.mp4')]
    assert len(videos)==1 and videos[0]['subfolder']==NAMESPACE
    query={k:videos[0][k] for k in ('filename','subfolder','type')}
    data=http('/view?'+parse.urlencode(query))
    media.write_bytes(data)
    record={'case':key,'seed':seed,'condition':arm,'checkpoint':g['prompt']['1']['inputs']['unet_name'],
            'first_frame_sha256':first_sha,'first_frame_node':g['prompt']['19']['class_type'],
            'video_sha256':hashlib.sha256(data).hexdigest(),'request_id':job,'seconds_to_download':round(time.time()-state['submit_epoch'],2),
            'width':384,'height':256,'steps':4,'queued_when_idle':state['empty_queue_observed'],'remote_completion':True}
    atomic(receipt,record)
    print(key,'completed', flush=True)
    return record


if __name__=='__main__':
    RESULTS.mkdir(exist_ok=True)
    pids=workers()
    records=[generate(s,a) for s in DESIGN['seeds'] for a in DESIGN['arms']]
    atomic(RESULTS/'remote-receipt.json',{'runs':records,'existing_worker_count':len(pids),
            'same_service_processes':pids==workers(),'design_sha256':hashlib.sha256((BASE/'design.json').read_bytes()).hexdigest()})

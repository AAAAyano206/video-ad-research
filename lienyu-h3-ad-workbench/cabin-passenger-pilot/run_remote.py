"""Submit one low-priority original-H3 graph at a time while the service is idle."""
import hashlib
import json
import sys
import time
from pathlib import Path
from urllib import parse, request

ROOT = Path(__file__).resolve().parent
DESIGN = json.loads((ROOT / 'design.json').read_text())
DEPLOY = Path.home() / 'work/minimax-h3-deployment'
sys.path.insert(0, str(DEPLOY / 'h3_bridge'))
from bridge import make_workflow, validate

PORT = 8191
BASE = f'http://127.0.0.1:{PORT}'
NAMESPACE = 'research-cabin-passenger-20261202'
RESULTS = ROOT / 'results'


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def http(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = request.Request(BASE + path, data=data, headers={'Content-Type':'application/json'})
    with request.urlopen(req, timeout=20) as response:
        return response.read()


def client(path, body=None):
    return json.loads(http(path, body))


def workers():
    return {str(i):(DEPLOY / 'runtime' / f'worker-{i}.pid').read_text().strip() for i in range(1,5)}


def run(seed, arm, extra):
    name = f'{seed}-{arm}'
    out = RESULTS / name
    out.mkdir(exist_ok=True)
    receipt = out / 'receipt.json'
    if receipt.exists():
        record = json.loads(receipt.read_text())
        assert hashlib.sha256((out / 'video.mp4').read_bytes()).hexdigest() == record['sha256']
        return record
    prompt = DESIGN['common'] + ' ' + extra
    spec = validate({
        'model':'MiniMax-H3','content':[{'type':'text','text':prompt}],
        'duration':DESIGN['duration'],'ratio':'16:9','resolution':'native',
        'local_options':{'preset':'custom','ratio':'16:9','width':DESIGN['width'],
            'height':DESIGN['height'],'steps':DESIGN['steps'],'seed':str(seed)}})
    workflow = make_workflow(spec, name)
    workflow['prompt']['16']['inputs']['filename_prefix'] = f'{NAMESPACE}/{name}'
    # In the native ComfyUI priority queue smaller numbers are served first.
    workflow['number'] = 1_000_000_000
    submit = out / 'submission.json'
    if not submit.exists():
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            queue = client('/queue')
            if not (queue['queue_running'] or queue['queue_pending']):
                break
            time.sleep(3)
        else:
            raise RuntimeError('No idle window on the assigned endpoint')
        write(out / 'workflow.json', workflow)
        start = time.time()
        pid = client('/prompt', workflow)['prompt_id']
        write(submit, {'prompt_id':pid,'submit_epoch':start,'queue_observed_empty':True})
    sent = json.loads(submit.read_text())
    pid = sent['prompt_id']
    for i in range(240):
        item = client('/history/' + pid).get(pid)
        if item:
            if not item['status']['completed']:
                raise RuntimeError(item['status'])
            break
        time.sleep(1)
    else:
        raise TimeoutError(pid)
    write(out / 'history.json', item)
    media = [m for values in item['outputs']['16'].values() if isinstance(values, list)
             for m in values if isinstance(m,dict) and m.get('filename','').endswith('.mp4')]
    assert len(media) == 1 and media[0]['subfolder'] == NAMESPACE
    video = http('/view?' + parse.urlencode({key:media[0][key] for key in ('filename','subfolder','type')}))
    (out / 'video.mp4').write_bytes(video)
    record = {'seed':seed,'arm':arm,'prompt_id':pid,'sha256':hashlib.sha256(video).hexdigest(),
              'bytes':len(video),'request_to_download_s':round(time.time()-sent['submit_epoch'],2),
              'checkpoint':workflow['prompt']['1']['inputs'].get('unet_name'),
              'output':media[0]}
    write(receipt, record)
    print(name, 'completed', record['request_to_download_s'], flush=True)
    return record


if __name__ == '__main__':
    RESULTS.mkdir(exist_ok=True)
    before = workers()
    records = [run(seed,arm,extra) for seed in DESIGN['seeds'] for arm,extra in DESIGN['arms'].items()]
    after = workers()
    write(RESULTS/'remote-summary.json', {'port':PORT,'namespace':NAMESPACE,'workers_before':before,
        'workers_after':after,'same_service_pids':before==after,'design_sha256':hashlib.sha256((ROOT/'design.json').read_bytes()).hexdigest(),
        'runs':records})

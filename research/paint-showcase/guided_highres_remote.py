"""Bound a 576×384 same-shot sample to an idle research worker."""
from __future__ import annotations

import json
from urllib import request


def highres_process(payload):
    worker = int(payload['worker'])
    if worker != 2 or int(payload['skip'])!=2:
        raise ValueError('The resolution test is bounded to worker 2 and the two-step tail')
    get = client(worker)
    queue = get('/queue')
    if queue['queue_running'] or queue['queue_pending']:
        raise RuntimeError('Research worker 2 is active')
    devices = get('/system_stats')['devices']
    minimum = 44 * (1024**3)
    if len(devices)!=2 or min(d['vram_free'] for d in devices)<minimum:
        raise RuntimeError('Two-card free memory is below the bounded showcase budget')
    pids = process_ids()
    stock = workflow

    def resolution_workflow(*args):
        graph,sha = stock(*args)
        graph['7']['inputs'].update(width=576,height=384)
        return graph,sha

    globals()['workflow'] = resolution_workflow
    try:
        result = guided_process(payload)
        result['receipt']['native_resolution'] = [576,384]
        result['receipt']['idle_preflight_free_vram'] = [d['vram_free'] for d in devices]
        result['receipt']['processes_unchanged_across_preflight'] = process_ids()==pids
        return result
    finally:
        globals()['workflow'] = stock

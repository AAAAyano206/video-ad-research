"""Read the live reference node contract and an already executed Ref2VA graph."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

DEPLOY = Path.home() / 'work/minimax-h3-deployment'
ARCHIVED = 'bdb17784-d3c9-45f4-af2f-ac67d6f15acb'
KINDS = ('MiniMaxH3ReferenceToVideo', 'MiniMaxH3TurboSampler', 'SplitSigmas', 'LoadVideo', 'GetVideoComponents')


def get(path):
    with urlopen('http://127.0.0.1:8189' + path, timeout=15) as response:
        return json.load(response)


def installed_source():
    result = {}
    root = DEPLOY / 'ComfyUI'
    for folder in ('comfy', 'comfy_extras', 'custom_nodes'):
        for path in (root / folder).rglob('*.py'):
            if not any(token in str(path).lower() for token in ('minimax', 'h3')):
                continue
            encoded = path.read_bytes()
            code = encoded.decode(errors='replace')
            for kind in KINDS[:2]:
                if f'class {kind}(' in code:
                    lines = code.splitlines()
                    start = next(i for i, line in enumerate(lines) if line.startswith(f'class {kind}('))
                    stop = next((i for i in range(start + 1, len(lines)) if lines[i].startswith('class ')), len(lines))
                    result[kind] = {'path': str(path.relative_to(DEPLOY)), 'sha256': hashlib.sha256(encoded).hexdigest(),
                                    'code': '\n'.join(lines[start:stop])}
    return result


def probe():
    queue = get('/queue')
    done = get('/history/' + ARCHIVED).get(ARCHIVED, {})
    path = DEPLOY / 'h3_bridge' / 'bridge.py'
    bridge = path.read_text().splitlines()
    return {'archive_completed': done.get('status', {}).get('completed'),
            'archived_graph': done.get('prompt', [None, None, None])[2],
            'queue': [len(queue['queue_running']), len(queue['queue_pending'])],
            'devices': get('/system_stats')['devices'],
            'nodes': {kind: get('/object_info/' + kind).get(kind, {}) for kind in KINDS},
            'sources': installed_source(),
            'bridge_ref2va': [line.strip() for line in bridge if ('ref2va' in line or 'MiniMaxH3ReferenceToVideo' in line)]}

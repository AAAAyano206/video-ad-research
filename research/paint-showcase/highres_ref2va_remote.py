"""Use the archive-verified original Ref2VA graph with a saved masked latent."""
from __future__ import annotations

from copy import deepcopy
import re
import subprocess

REF_CHECKPOINT = 'minimax_h3_ref2va_pruned_int8_convrot.safetensors'
REF_TURBO = 'minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors'
BUDGET_PROOF = ('33ac7f29-209f-48fc-8cab-57343f187b56', '3e24b964-b091-4953-a1f0-3abc3c20f7ab')
WORKER_FOUR_IMAGE_PROOF = '99121f38-1570-4ebd-9cf6-c44c17104835'
WORKER_FOUR_VIDEO_PROOF = 'b91e5933-ca0d-4c20-ae27-ee3a35f7c0ee'


def worker_two_physical_memory(pids):
    own_pid = pids[1]
    proc_env = (Path('/proc') / own_pid / 'environ').read_bytes().split(b'\0')
    if b'ASCEND_RT_VISIBLE_DEVICES=2,3' not in proc_env:
        raise RuntimeError('The worker 2 physical device mapping changed')
    usage = subprocess.check_output(['npu-smi', 'info'], text=True, timeout=10)
    free, mapped = {}, set()
    package, health = -1, None
    for line in usage.splitlines():
        status = re.match(r'^\|\s*(\d+)\s+Ascend\w*\s*\|\s*(\S+)', line)
        if status:
            package, health = int(status[1]), status[2]
        chip = re.match(r'^\|\s*(\d+)\s+(\d+)\s*\|\s*([\dA-Fa-f:.]+)\s*\|.*\s(\d+)\s*/\s*(\d+)\s*\|$', line)
        if chip and package == 1 and int(chip[2]) in (2, 3) and health == 'OK':
            free[int(chip[2])] = (int(chip[5]) - int(chip[4])) * 1024 ** 2
        process = re.match(r'^\|\s*(\d+)\s+(\d+)\s*\|\s*(\d+)\s*\|\s*\S+\s*\|\s*\d+', line)
        if process and process[3] == own_pid and int(process[1]) == 1:
            mapped.add(int(process[2]))
    if set(free) != {2, 3} or mapped != {0, 1}:
        raise RuntimeError('Worker 2 physical mapping needs both healthy cards and its own resident PID')
    return [free[2], free[3]]


def verified_reference_graph(get, identifier, *, video=True):
    history = get('/history/' + identifier).get(identifier, {})
    if not history.get('status', {}).get('completed'):
        raise RuntimeError('A required actual successful Ref2VA archive is unavailable')
    graph = history['prompt'][2]
    if (graph['7']['class_type'] != 'MiniMaxH3ReferenceToVideo'
            or graph['1']['inputs']['unet_name'] != REF_CHECKPOINT
            or graph['6']['inputs']['lora_name'] != REF_TURBO
            or graph['6']['inputs']['strength_model'] != 1.0
            or graph['5']['inputs']['npu_count'] != '2'
            or graph['9']['class_type'] != 'MiniMaxH3TurboSampler'
            or ('ref_videos.ref_video_0' in graph['7']['inputs']) != video):
        raise ValueError('The archive used another model or omitted continuous video conditioning')
    return graph


def ref2va_process(payload):
    worker = int(payload['worker'])
    stills = [base64.b64decode(image, validate=True) for image in payload.get('stills', [])]
    if (worker, len(stills)) not in ((2, 0), (4, 3)) or int(payload['skip']) != 2:
        raise ValueError('Expected the isolated two-step continuous or continuous-plus-stills arm')
    if any(not bits.startswith(b'\x89PNG\r\n\x1a\n') or len(bits) > 2 * 1024 ** 2
           or struct.unpack('>2I', bits[16:24]) != (160, 64) for bits in stills):
        raise ValueError('Material stills must contain the declared bounded native crop size')
    get = client(worker)
    guard_physical = payload.get('verify_physical_memory') is True
    if guard_physical and worker != 2:
        raise ValueError('The verified physical guard is only for worker 2')
    queue = get('/queue')
    if queue['queue_running'] or queue['queue_pending']:
        raise RuntimeError(f'Worker {worker} is active, so the new research graph was not submitted')
    memory = [device['vram_free'] for device in get('/system_stats')['devices']]
    if len(memory) != 2 or min(memory) < 55 * 1024 ** 3:
        raise RuntimeError('Two-device native path has less than 55 GiB free per device')
    pids = process_ids()
    archive = 'bdb17784-d3c9-45f4-af2f-ac67d6f15acb'
    prior_worker = client(2)
    reference_nodes = verified_reference_graph(prior_worker, archive)
    for identifier in BUDGET_PROOF:
        large = verified_reference_graph(prior_worker, identifier)['7']['inputs']
        if (large['width'], large['height'], large['length']) != (768, 768, 124):
            raise ValueError('The recorded same-model memory precedent changed')
    ref_schema = get('/object_info/MiniMaxH3ReferenceToVideo')['MiniMaxH3ReferenceToVideo']['input']
    if 'ref_videos' not in ref_schema['optional']:
        raise ValueError('Running worker does not expose the required native video reference input')
    if stills:
        video_proof = verified_reference_graph(get, WORKER_FOUR_VIDEO_PROOF)['7']['inputs']
        still_proof = verified_reference_graph(get, WORKER_FOUR_IMAGE_PROOF, video=False)['7']['inputs']
        if ('ref_images' not in ref_schema['optional'] or (video_proof['width'], video_proof['height']) != (384, 256)
                or (still_proof['width'], still_proof['height']) != (1344, 768)
                or sum(k.startswith('ref_images.') for k in still_proof) != 3):
            raise ValueError('Worker 4 reference history or node contract changed')

    guide = base64.b64decode(payload['guide'], validate=True)
    original_prompt = payload['prompt']
    wire_hash = sha(guide)
    still_hashes = [sha(bits) for bits in stills]
    marker = sha(json.dumps([wire_hash, *still_hashes]).encode()) if stills else wire_hash
    research_prompt = original_prompt + '\n<research-asset-sha256:' + marker + '>'
    state = {'worker': worker, 'seed': int(payload['seed']), 'skipped_sigmas': 2,
             'latent_sha256': sha(base64.b64decode(payload['latent'], validate=True)),
             'mask_sha256': sha(base64.b64decode(payload['mask'], validate=True)), 'prompt': research_prompt}
    task = sha(json.dumps(state, sort_keys=True).encode())[:24]
    work = Path.home() / 'work/h3-studio-native-masked-ref2va'
    folder = work / task
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    guide_name = f'h3-ref2va-research-{task}-guide.mp4'
    still_names = [f'h3-ref2va-research-{task}-still-{i}.png' for i in range(len(stills))]
    archived_hash = sha(json.dumps(reference_nodes, sort_keys=True).encode())
    standard_workflow, previous_work, previous_model = workflow, WORK, MODEL

    def graph(task_id, latent_name, mask_name, marker, seed, skip):
        if task_id != task or marker != research_prompt:
            raise ValueError('Request no longer matches its bound latent and guide')
        masked, _ = standard_workflow(task_id, latent_name, mask_name, original_prompt, seed, skip)
        for idx in ('1', '2', '3', '4', '5', '6', '7', '9', '10', '11'):
            masked[idx] = deepcopy(reference_nodes[idx])
        masked['7']['inputs'] = {'clip': ['5', 1], 'vae': ['5', 2], 'audio_vae': ['5', 3],
                                 'prompt': original_prompt, 'width': 576, 'height': 384, 'length': 158,
                                 'ref_image_size': 'match', 'ref_videos.ref_video_0': ['41', 0]}
        masked['40'] = node('LoadVideo', file=guide_name)
        masked['41'] = node('GetVideoComponents', video=['40', 0])
        for i, filename in enumerate(still_names):
            idx = str(42 + i)
            masked[idx] = node('LoadImage', image=filename)
            masked['7']['inputs'][f'ref_images.ref_image_{i}'] = [idx, 0]
        return masked, archived_hash

    with (folder / 'guide.lock').open('a') as local_lock:
        fcntl.flock(local_lock, fcntl.LOCK_EX)
        globals().update(WORK=work, MODEL=REF_CHECKPOINT, workflow=graph)
        remote_dir = DEPLOY / 'instances' / f'worker-{worker}' / 'input'
        assets = [(remote_dir / guide_name, guide), *zip((remote_dir / name for name in still_names), stills, strict=True)]
        result = None
        try:
            if not (folder / 'receipt.json').exists():
                for remote, bits in assets:
                    if not remote.exists():
                        source = folder / remote.name
                        atomic(source, bits)
                        os.link(source, remote)
                    if sha(remote.read_bytes()) != sha(bits):
                        raise ValueError('Isolated reference asset hash mismatch')
            physical = None
            if guard_physical:
                physical = worker_two_physical_memory(pids)
                memory = [device['vram_free'] for device in get('/system_stats')['devices']]
                queue = get('/queue')
                if (len(memory) != 2 or min(*physical, *memory) < 55 * 1024 ** 3
                        or queue['queue_running'] or queue['queue_pending'] or process_ids() != pids):
                    raise RuntimeError('Ref2VA did not meet the simultaneous physical/API budget or idle/PID checks')
            result = process(payload | {'prompt': research_prompt})
            result['receipt'].update(prompt=original_prompt, guide_sha256=wire_hash,
                                     still_sha256s=still_hashes,
                                     reference_graph_sha256=archived_hash, archived_model_proof=archive,
                                     native_memory_precedents=BUDGET_PROOF, preflight_free_vram=memory,
                                     processes_unchanged_across_preflight=pids == process_ids(),
                                     target_canvas=[576, 384], reference_canvas=[384, 256],
                                     continuous_reference_frames=158)
            if physical is not None:
                result['receipt'].update(physical_free_bytes_before_dispatch=physical,
                                         physical_card_ids=[2, 3], minimum_free_per_card_gib=55)
            if stills:
                result['receipt'].update(worker_4_bucket_proofs=[WORKER_FOUR_IMAGE_PROOF, WORKER_FOUR_VIDEO_PROOF],
                                         still_canvas=[160, 64])
            return result
        finally:
            # An uncertain submission still needs its original research input.
            if result is not None or not (folder / 'started.json').exists():
                for remote, _ in assets:
                    remote.unlink(missing_ok=True)
            globals().update(WORK=previous_work, MODEL=previous_model, workflow=standard_workflow)

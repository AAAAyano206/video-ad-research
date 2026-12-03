"""Edit a genuine archived Ref2VA research shot into a different paint variant."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent/'paint-b-door'), str(HERE.parent/'paint-realism-review')]
from review_door import shared, three_way
from material_transfer import aligned_landmarks, source_state, warp

sys.path.insert(0, str(HERE.parent/'paint-physics-ab'))
from base import ref
from engine.modelarts import ssh_argv

WORK = ROOT/'.runtime/paint-showcase/alternative'
SOURCE = ROOT/'.runtime/paint-realism-review/red-reference/hero.mp4'
SOURCE_RECEIPT = HERE.parent/'paint-realism-review/evidence/native-reference.json'
ANCHORS = HERE.parent/'paint-realism-review/red-anchors.json'
DIRECT = ROOT/'.research-archive/legacy-demos/automotive-ad-paint-retake-demo/media/red-direct.mp4'
DIRECT_BLUE = ROOT/'.research-archive/legacy-demos/automotive-ad-paint-retake-demo/media/blue-direct.mp4'
LUMA = np.array([.2126,.7152,.0722],np.float32)


def queue_and_pids():
    check = '''import json,urllib.request
from pathlib import Path
q=json.load(urllib.request.urlopen('http://127.0.0.1:8190/queue',timeout=8))
runtime=Path.home()/'work/minimax-h3-deployment/runtime'
print(json.dumps({'running':len(q['queue_running']),'pending':len(q['queue_pending']),
                 'pids':[(runtime/f'worker-{i}.pid').read_text().strip() for i in range(1,5)]}))'''
    p = subprocess.run([*ssh_argv(),shlex.join(['python3','-c',check])],capture_output=True,text=True,
                       check=True,timeout=25)
    result = json.loads(p.stdout)
    if result['running'] or result['pending']:
        raise RuntimeError('ModelArts research worker 3 is busy; no job submitted')
    return result['pids']


def scope_and_target(source, finish):
    _, coverage, hood, shoulder, door, car, guard, _, fingerprints = source_state()
    master_points, source_points = aligned_landmarks(json.loads(ANCHORS.read_bytes()),len(source))
    h,w = source.shape[1:3]
    yy,xx = np.mgrid[:h,:w]
    grid = np.stack((xx,yy),axis=-1).reshape(-1,2).astype(np.float32)
    packed = np.stack([coverage,np.maximum.reduce((hood,shoulder,door)),guard,car],axis=-1).astype(np.float32)
    alpha = np.empty(source.shape[:-1],np.float32)
    guard_scope = np.empty_like(alpha)
    edited = source.copy()
    for i,(clip,master_key,donor_key,p) in enumerate(zip(source,master_points,source_points,packed,strict=True)):
        extent,panels,guarded,body = np.moveaxis(warp(p,donor_key,master_key,grid),-1,0)
        rgb = clip.astype(np.float32)/255.
        y = rgb@LUMA
        red = rgb[...,0]-np.maximum(rgb[...,1],rgb[...,2])
        start, end = (.002,.028) if finish!='balanced' else (.007,.044)
        coat = ref.smoothstep(red,start,end) * ref.smoothstep(y,.011,.045)
        protected = np.maximum(ref.smoothstep(guarded,.07,.44),
                               ref.smoothstep(rgb[...,2]-rgb[...,0],.030,.10))
        # Mapped component geometry defines admissible paint; the actual
        # Ref2VA samples independently pin the cool glass and specular rims.
        known = ref.smoothstep(extent,.17,.58) * ref.smoothstep(panels,.10,.37) * ref.smoothstep(body,.72,.99)
        if finish=='spectral':
            diffuse = ref.smoothstep(y,.022,.072)*(1.-ref.smoothstep(y,.37,.60))
            coat = np.maximum(coat,.82*diffuse)
        paint = np.minimum(1.,known*coat*1.42)*(1.-protected)
        alpha[i] = paint
        guard_scope[i] = np.minimum(body,protected)
        hue = np.array([-.150,-.031,.82] if finish!='balanced' else [-.095,-.024,.525],np.float32)
        hue -= hue@LUMA
        if finish=='spectral':
            preserve = ref.smoothstep(y,.25,.48)
            lift = .52*(np.sqrt(y)-y)*(1.-ref.smoothstep(y,.17,.44))
            pigment = .076+np.maximum(0.,red)*2.30+.14*y*(1.-y)
            material = np.clip((y+lift)[...,None]+pigment[...,None]*hue,0,1)
        else:
            if finish=='royal':
                y += .16*(np.sqrt(y)-y)*(1.-ref.smoothstep(y,.18,.38))
            material = np.clip(y[...,None]+(.045+np.maximum(0.,red)*1.80)[...,None]*hue,0,1)
            preserve = ref.smoothstep(y,.20,.43)
        value = rgb + (paint*(1.-.80*preserve))[...,None]*(material-rgb)
        edited[i] = np.rint(255*np.clip(value,0,1)).astype(np.uint8)
    if not np.array_equal(edited[alpha==0],source[alpha==0]):
        raise ArithmeticError('The color target changed geometry outside supported paint')
    if np.count_nonzero(alpha[134]>.25)<200:
        raise ValueError('Insufficient alternate paint coverage for a meaningful color change')
    return edited,alpha,guard_scope,fingerprints


def run(out, finish):
    cv2.setNumThreads(2)
    out.mkdir(exist_ok=True,parents=True)
    frozen = json.loads(SOURCE_RECEIPT.read_bytes())
    if ref.digest(SOURCE)!=frozen['video_sha256'] or frozen['reference_sha256']!=ref.MASTER_SHA256:
        raise ValueError('Unexpected alternate source or input lineage')
    result_path = out/'summary.json'
    recipe_path = out/'recipe.json'
    recipe = {'finish':finish,'source_sha256':frozen['video_sha256'],'anchors_sha256':ref.digest(ANCHORS)}
    if recipe_path.exists() and json.loads(recipe_path.read_bytes())!=recipe:
        raise ValueError('The output directory contains a different material recipe')
    if result_path.exists() and json.loads(result_path.read_bytes()).get('finish','balanced')!=finish:
        raise ValueError('The output directory contains a different material finish')
    ref.dump(recipe_path,recipe)
    source = ref.read_rgb(SOURCE)
    painted,alpha,guard,figures = scope_and_target(source,finish)
    np.savez_compressed(out/'scope.npz',paint=alpha,guard=guard)
    pids = queue_and_pids()
    receipts, codes = {}, {}
    for label,picture in (('source',source),('guide',painted)):
        folder = out/label
        folder.mkdir(exist_ok=True)
        file = folder/'reference.mp4'
        ref.write_reference(file,picture)
        if queue_and_pids()!=pids:
            raise RuntimeError('ModelArts resident services changed during research')
        code, receipts[label] = ref.vae_job('encode',file,folder,3)
        codes[label] = ref.read_latent(code)
        print(label,'native VAE encode',receipts[label]['seconds'],flush=True)
    lane = out/'trial'
    lane.mkdir(exist_ok=True)
    current, desired = codes['source'], codes['guide']
    mask = np.minimum(1.,(2.5 if finish!='balanced' else 2.0)*ref.latent_mask(alpha))
    edited = current + mask * (desired-current)
    if not np.array_equal(edited[np.broadcast_to(mask==0,edited.shape)],current[np.broadcast_to(mask==0,current.shape)]):
        raise ArithmeticError('Latent content escaped the tracked support')
    edited, projection = ref.weight_guard(edited,current,ref.latent_mask(guard),
                                          ref.projection(ref.PREVIOUS/'tight'))
    if projection['rank']!=1 or projection['relative_change']<=0:
        raise ArithmeticError('The isolated weight intervention is missing')
    ref.save_latent(lane/'edited.latent',edited)
    if queue_and_pids()!=pids:
        raise RuntimeError('ModelArts resident services changed during research')
    original_decode,receipts['source_decode'] = ref.vae_job('decode',out/'source/code.latent',out/'source',3)
    if queue_and_pids()!=pids:
        raise RuntimeError('ModelArts resident services changed during research')
    decoded,receipts['edited_decode'] = ref.vae_job('decode',lane/'edited.latent',lane,3)
    if queue_and_pids()!=pids:
        raise RuntimeError('ModelArts resident services changed during research')
    delta = ref.read_rgb(decoded).astype(np.float32)-ref.read_rgb(original_decode).astype(np.float32)
    delta = ref.stabilize_difference(delta,alpha,ref.flow_maps(source))
    applied = np.minimum(1.,alpha*(1.75 if finish!='balanced' else 1.50))
    picture = np.rint(np.clip(source + applied[...,None]*delta,0,255)).astype(np.uint8)
    if not np.array_equal(picture[applied==0],source[applied==0]):
        raise ArithmeticError('A picture changed outside the tracked paint before encoding')
    raw = out/'raw'
    raw.mkdir(exist_ok=True)
    variant = raw/'variant-001.mp4'
    ref.encode(variant,picture)
    print('native VAE decodes',receipts['source_decode']['seconds'],receipts['edited_decode']['seconds'],flush=True)
    delivery = out/'delivery'
    manifest = delivery/'delivery.json'
    if not manifest.is_file():
        env,_ = shared.encoder(out,8)
        shared.run(sys.executable,ROOT/'research/fresh100/delivery.py','--master',SOURCE,'--decoded',raw,
                   '--count',1,'--group-size',1,'--jobs',1,'--output',delivery,'--work',out/'hypit',env=env)
    ledger = json.loads(manifest.read_bytes())
    final = delivery/'variants/variant-001.mp4'
    entry = ledger['variants'][0]
    if (ledger['master']['source_sha256']!=ref.digest(SOURCE) or entry['source_sha256']!=ref.digest(variant)
            or entry['file_sha256']!=ref.digest(final) or not ledger['audio']['pcm_identical_to_source']):
        raise ValueError('Hypit delivery is not bound to the alternate shot and variant')
    if (out/'red-door-comparison.mp4').exists():
        (out/'red-door-comparison.mp4').unlink()
    independent = DIRECT_BLUE if finish=='spectral' else DIRECT
    movie = three_way((SOURCE,final,independent),out,title='备用母版 · 真实潜空间换漆比较',
                       labels=('Ref2VA 备用母版','钴蓝 · 原 H3 VAE、秩一干预、Hypit','H3 直出 · 独立对照'))
    finished = ref.read_rgb(final)
    font = shared.font(17,True)
    canvas = Image.new('RGB',(1176,310),'#121c22')
    drawing = ImageDraw.Draw(canvas)
    for i,(label,image) in enumerate((('Ref2VA 备用母版',source[134]),('原 H3 VAE 潜空间钴蓝',finished[134]),
                                      ('H3 独立对照',ref.read_rgb(independent)[134]))):
        x = 8+392*i
        drawing.text((x,14),label,font=font,fill='#f3faf9')
        canvas.paste(Image.fromarray(image),(x,45))
    canvas.save(out/'focus.jpg',quality=95,subsampling=0)
    roi = alpha[134]>.35
    before,after = (img[134,roi].astype(np.float32) for img in (source,finished))
    score = lambda pixels: float(np.median(pixels[:,2]-pixels[:,0]))
    score_by_frame = [(score(original[a>.35].astype(np.float32)),score(change[a>.35].astype(np.float32)))
                      for original,change,a in zip(source,finished,alpha,strict=True) if np.count_nonzero(a>.35)>=48]
    ref.dump(result_path,{'source_kind':'archived source-conditioned Ref2VA research shot; independent direct H3 is comparison only',
          'finish':finish,'reference_only_appearance_clip_sha256':ref.digest(independent),
          'source_sha256':ref.digest(SOURCE),'source_receipt_sha256':ref.digest(SOURCE_RECEIPT),'anchors_sha256':ref.digest(ANCHORS),
          'mask_sources':figures,'scope_sha256':ref.digest(out/'scope.npz'),'original_vae_jobs':receipts,'new_t2v_jobs':0,
          'new_video_denoising_jobs':0,'isolated_rank_one_projection':projection,'processes_unchanged':True,
          'candidate_source_sha256':ref.digest(variant),'candidate':entry,'comparison':movie,'audio':ledger['audio'],
          'focus_558_median_blue_minus_red_before':score(before),'focus_558_median_blue_minus_red_after':score(after),
          'focus_558_pixels':int(roi.sum()),'paint_color_measured_frames':len(score_by_frame),
          'paint_color_median_blue_minus_red_by_frame':np.median(score_by_frame,axis=0).tolist(),
          'outside_tracked_paint_changed_before_encoding':0})
    print(f'{final} focus at 5.58s blue minus red {score(before):g} -> {score(after):g}',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    p.add_argument('--finish',choices=('balanced','royal','spectral'),default='balanced')
    args = p.parse_args()
    out = args.out or (WORK if args.finish=='balanced' else WORK/args.finish)
    run(out.resolve(),args.finish)

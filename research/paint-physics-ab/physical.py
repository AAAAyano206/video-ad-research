"""Fit a paint-only differential reflection to this frozen H3 master."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'research' / path) for path in ('paint-realism-review', 'paint-retake')]
import material_transfer as previous
from parts import ANCHORS, component, local_grid
from quality import presentation_font

ref = previous.ref
BASE_RED = ROOT/'.runtime/paint-realism-review/reflection-transfer/appearance-reference.mp4'
DEFAULT_OUT = ROOT/'.runtime/paint-physics-ab/physical'
HOLDOUT = (64, 104, 134)
PANELS = ('hood', 'shoulder', 'door')
# Side base pitch, shoulder roll, shoulder center/width, longitudinal twist;
# front pitch, projected hood longitudinal/cross slope; reflected world
# elevation of the barrier, its rough angular width and sun azimuth/elevation.
INITIAL = np.array([.13,.49,.12,.30,.19, .73,.43,-.13, -.06,.135,.37,.38, 0.,0.,0.,0.,0.,0.])
MINIMUM = np.array([-.24,.17,-.32,.15,-.26, .43,.12,-.49, -.38,.055,-.5,.12, -.75,-.65,-.4,-.65,-.6,-.35])
MAXIMUM = np.array([.48,.85,.62,.66,.46, 1.14,.79,.42, .26,.29,1.1,.75, .75,.65,.43,.65,.6,.35])


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-7)


def coordinate_field(car_box, index, shape, silhouette):
    x, y = local_grid(shape, car_box)
    y = np.broadcast_to(y,shape)
    x = np.broadcast_to(x,shape)
    shoulder = component(ANCHORS,6,index)
    front_wheel = component(ANCHORS,1,index)
    near_lamp = component(ANCHORS,3,index)
    cabin = component(ANCHORS,0,index)
    seam = np.interp(x[0],shoulder[:,0],shoulder[:,1])[None,:]
    side_u = np.clip((x-shoulder[0,0])/(near_lamp[0]-shoulder[0,0]),-.13,1.27)
    side_v = np.clip((y-seam)/.30,-.65,1.4)
    hood_rear = np.interp(x[0],[cabin[-2,0],.995],[cabin[-2,1]-.022,.34])[None,:]
    # The silhouette directly bounds the observed top face. Use the windshield
    # edge nearby and measured silhouette toward the far half of the hood.
    top = np.argmax(silhouette,axis=0)
    valid = silhouette.any(axis=0)
    if valid.any():
        top = np.interp(np.arange(len(top)),np.flatnonzero(valid),top[valid])
    top = (top-car_box[1])/(car_box[3]-car_box[1])
    end = ref.smoothstep(x,cabin[-2,0],cabin[-2,0]+.135)
    hood_top = (1.-end)*hood_rear+end*top[None,:]
    hood_u = np.clip((x-near_lamp[0]+.05)/(1.03-near_lamp[0]),-.35,1.20)
    hood_v = np.clip((y-hood_top)/.32,-.40,1.37)
    front = ref.smoothstep(x,front_wheel[0]+.025,near_lamp[0]+.095)
    upper = 1.-ref.smoothstep(hood_v,.55,1.15)
    hood_weight = np.clip(front*upper,0,1)
    yaw = .78-1.29*(front_wheel[0]-component(ANCHORS,2,index)[0])
    yy,xx = np.mgrid[:shape[0],:shape[1]]
    vie = unit(np.stack(((shape[1]/2-xx)/395.,(yy-shape[0]/2)/395.,np.ones_like(xx)),axis=-1))
    return np.stack((side_u,side_v,hood_u,hood_v,hood_weight,np.full(shape,yaw),*np.moveaxis(vie,-1,0)),axis=-1).astype(np.float32)


def polar(pitch, yaw):
    cosine = np.cos(pitch)
    return np.stack((np.sin(yaw)*cosine,np.sin(pitch),np.cos(yaw)*cosine),axis=1)


def fields(coordinates, p, planar=False):
    u,v,h,d,w,yaw,*view = coordinates.T
    view = np.stack(view,axis=1)
    shape_u = u-.54
    bend = p[12]*shape_u + p[13]*shape_u**2
    side_pitch = np.full_like(u,p[0]) if planar else p[0]-p[1]*np.tanh((v-p[2]-bend)/p[3])+p[4]*shape_u
    hood_u = h-.45
    hood_pitch = np.full_like(h,p[5]) if planar else p[5]-p[6]*(d-.34)+p[7]*hood_u+p[14]*hood_u**2
    side = polar(side_pitch,-yaw + ((.20+p[15])*shape_u + p[16]*(v-.30) if not planar else 0))
    hood = polar(hood_pitch,.24+.25*yaw + (.31*(h-.5)+p[17]*(d-.42) if not planar else 0))
    normal = unit(side+(hood-side)*w[:,None])
    ndv = np.clip(np.einsum('ij,ij->i',normal,view),0,1)
    reflected = 2.*ndv[:,None]*normal-view
    rx,ry,rz = reflected.T
    # The colors have the actual master sky, barrier and road as anchors. The
    # angular frequencies are limited by these rough solid-angle models.
    upper = ref.smoothstep(ry,-.11,.40)
    lower = ref.smoothstep(-ry,-.04,.54)
    # Warm barrier along the side of the road, with narrower exposure when too
    # far to the side. The angular elevations are world-relative in our fixed
    # camera approximation, so a common function drives all fitted frames.
    barrier = np.exp(-.5*((ry-p[8]-.10*rx)/p[9])**2) * (.40+.60*ref.smoothstep(rx,-.51,.31))
    sun_direction = np.array((np.sin(p[10])*np.cos(p[11]),np.sin(p[11]),np.cos(p[10])*np.cos(p[11])))
    sun_angle = reflected @ sun_direction
    gloss = np.exp(-np.maximum(0.,1.-sun_angle)/.060)
    fresnel = .040+.960*(1.-ndv)**5
    up = ref.smoothstep(normal[:,1],-.38,.92)
    down = ref.smoothstep(-normal[:,1],-.30,.66)
    return np.column_stack((np.ones_like(up),up,down,
                            upper*fresnel,lower*fresnel,barrier*fresnel,gloss*fresnel))


def source_colors(linear, frames):
    subset = linear[frames]
    sky = np.median(subset[:,10:57,23:360].reshape(-1,3),axis=0)
    barrier = np.median(subset[:,122:145,370:382].reshape(-1,3),axis=0)
    road = np.median(subset[:,226:250,24:365].reshape(-1,3),axis=0)
    colors = [np.ones(3),sky,road,sky,road,barrier, .45*sky+.55*np.array([1.,.90,.72])]
    rgb = np.asarray(colors,dtype=np.float32)
    return rgb / (rgb@ref.LUMA)[:,None]


def nnls(design, y):
    # Seven dimensional active-set nonnegative least squares, no package install.
    gram = design.T@design
    gram[np.diag_indices_from(gram)] += np.trace(gram)*.00014
    target = design.T@y
    coeff = np.zeros(len(target))
    for _ in range(25):
        for i in range(len(coeff)):
            coeff[i] = max(0.,coeff[i]+(target[i]-gram[i]@coeff)/gram[i,i])
    return coeff


def fit(x, y, y_rgb, rgb, is_planar=False):
    def objective(p):
        base = fields(x,p,is_planar)
        # Optimize against both the linear intensity and the observed hue of
        # environmental reflections, without inferring a fresh light per frame.
        design = np.concatenate((base,.27*(base[:,:,None]*rgb[None,:,:]).transpose(0,2,1).reshape(-1,base.shape[1])),axis=0)
        response = np.concatenate((y,.27*y_rgb.ravel()))
        coeff = nnls(design,response)
        pred = np.maximum(0.,base@coeff)
        rgb_error = ((base*coeff)@rgb)-y_rgb
        error = float(np.mean((np.sqrt(pred+.018)-np.sqrt(y+.018))**2)+.17*np.mean(rgb_error**2))
        error += .0012*float(np.mean(((p-INITIAL)/(MAXIMUM-MINIMUM))**2))
        return error, coeff

    params=INITIAL.copy()
    err, coeff = objective(params)
    allowed = (0,5,8,9,10,11) if is_planar else tuple(range(len(INITIAL)))
    evaluations=1
    for mult in (.28,.17,.095,.052,.027,.014):
        for i in allowed:
            center = params.copy()
            delta = mult*(MAXIMUM[i]-MINIMUM[i])
            for step in (-delta,delta):
                candidate = center.copy()
                candidate[i]=np.clip(center[i]+step,MINIMUM[i],MAXIMUM[i])
                score, estimate = objective(candidate)
                evaluations+=1
                if score<err:
                    err, coeff = score, estimate
                    params=candidate
    return params, coeff, err, evaluations


def silver_and_red(basis, weights, colors):
    shaped = basis*weights
    diffuse = shaped[:,:3]@colors[:3]
    env = shaped[:,3:]@colors[3:]
    clear_fresnel = env*.73
    paint_reflection = env*.27
    # Color modulation is a change to silver albedo and tinted base reflection,
    # never a rotation or paste of an H3 donor. Clearcoat is shared and keeps
    # the angular sky, road and barrier responses in linear light.
    silver = diffuse + clear_fresnel + paint_reflection
    red = (diffuse*np.array([.67,.063,.045])+clear_fresnel+
           paint_reflection*np.array([.89,.38,.30]))
    return silver, red


def panel_stats(original, modeled, region):
    ys,xs = np.where(region)
    if len(xs)<30:
        return None
    a,b = original[region],modeled[region]
    true_h = a>=np.quantile(a,.85)
    fit_h = b>=np.quantile(b,.85)
    gray = float(np.abs(a-b).mean())
    distance = float(np.linalg.norm(np.array([xs[true_h].mean(),ys[true_h].mean()])-
                                    np.array([xs[fit_h].mean(),ys[fit_h].mean()])))
    shoulder_centers = []
    for section in np.array_split(np.argsort(xs),5):
        if len(section)<15:
            continue
        ay,by = a[section],b[section]
        ay = ys[section][ay>=np.quantile(ay,.80)].mean()
        by = ys[section][by>=np.quantile(by,.80)].mean()
        shoulder_centers.append(float(abs(ay-by)))
    return {'luma_mae_linear':gray,'highlight_overlap_iou':float((true_h&fit_h).sum()/max(1,(true_h|fit_h).sum())),
            'highlight_centroid_error_px':distance,
            'stripwise_y_error_px':float(np.median(shoulder_centers)) if shoulder_centers else None,
            'highlight_xy':[float(xs[fit_h].mean()),float(ys[fit_h].mean())],
            'source_highlight_xy':[float(xs[true_h].mean()),float(ys[true_h].mean())]}


def table(rows):
    scored=[row for row in rows if row is not None]
    if not scored:
        return {}
    keys=('luma_mae_linear','highlight_overlap_iou','highlight_centroid_error_px','stripwise_y_error_px')
    return {k:round(float(np.mean([x[k] for x in scored if x[k] is not None])),6) for k in keys}


def evidence(frames, planar, curved, red, track, scores, out):
    margin, tilew, tileh, jump = 22,342,140,158
    canvas = Image.new('RGB',(4*tilew+5*margin,83+3*jump),'#ebf1f4')
    draw=ImageDraw.Draw(canvas)
    draw.text((margin,11),'银母版拟合与红漆差分　物理反射试验',font=presentation_font(26),fill='#143540')
    labels=('原银灰母版','平面法线基线','拟合曲面银层','红漆差分 · VAE 前')
    for j,label in enumerate(labels):
        draw.text((margin+j*(tilew+margin),52),label,font=presentation_font(16),fill='#245265')
    for row,i in enumerate(HOLDOUT):
        x0,y0,x1,y1=track[i]
        crop=(max(0,x0-3),max(0,y0-4),min(384,x1+3),min(256,y1+3))
        top=77+row*jump
        for j,arr in enumerate((frames,planar,curved,red)):
            image=Image.fromarray(arr[i]).crop(crop)
            image.thumbnail((tilew,tileh))
            left=margin+j*(tilew+margin)
            canvas.paste(image,(left,top))
            paint_scores=scores[str(i)].get('planar' if j==1 else 'curved',{})
            if j in (1,2):
                score=paint_scores.get('shoulder')
                if score:
                    note=f"肩线亮带中心差 {score['highlight_centroid_error_px']:.1f} px"
                    draw.text((left,top+tileh-2),note,font=presentation_font(14),fill='#395d6c')
        draw.text((margin,top+tileh-2),f'留出帧　{i} / {i/24:.2f} 秒',font=presentation_font(14),fill='#395d6c')
    canvas.save(out,quality=94,subsampling=0)


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    started=time.perf_counter()
    sha=ref.digest(previous.MASTER)
    if sha != ref.MASTER_SHA256:
        raise ValueError('This fit is authored for the frozen master.')
    frames,coverage,hood,shoulder,door,car,core,mattes,fingerprints=previous.source_state()
    track_record=json.loads(ref.TRACK.read_text()) if hasattr(ref,'TRACK') else json.loads((ROOT/'research/fresh100/structure-evidence/master-structure.json').read_text())
    if track_record['h3_master_sha256']!=sha:
        raise ValueError('Landmark trajectories have a different master.')
    track=[r['track_box'] for r in track_record['frame_observations']]
    panel_maps={'hood':hood,'shoulder':shoulder,'door':door}
    coarse=np.maximum.reduce((hood,shoulder,door))
    precise=np.maximum.reduce([mattes[k] for k in ref.PAINT_KEYS])
    support=ref.smoothstep(coverage,.34,.87)*ref.smoothstep(coarse,.12,.57)*car
    support*=(1.-ref.smoothstep(core,.05,.62))*(1.-ref.smoothstep(precise,.18,.78))
    train_frames=[i for i in range(3,len(frames),3) if all(abs(i-j)>5 for j in HOLDOUT)]
    linear=ref.to_linear(frames.astype(np.float32)/255.)
    rgb=source_colors(linear,train_frames)
    generator=np.random.default_rng(20261202)
    samples=[]; measured=[]
    for i in train_frames:
        coordinates=coordinate_field(track[i],i,frames.shape[1:3],car[i])
        # Stratified paint-region samples prevent the large hood from
        # overwhelming the narrow shoulder in the calibration objective.
        for name in PANELS:
            xx=np.flatnonzero((support[i]>.53)&(panel_maps[name][i]>.43))
            if not xx.size:
                continue
            sparse=generator.choice(xx,min(len(xx),111),replace=False)
            samples.append(coordinates.reshape(-1,9)[sparse]); measured.append(linear[i].reshape(-1,3)[sparse])
    x=np.concatenate(samples); actual=np.concatenate(measured)
    trained=[]
    fit_begin=time.perf_counter()
    for baseline in (True,False):
        p,weights,err,calls=fit(x,actual@ref.LUMA,actual,rgb,baseline)
        trained.append((p,weights,err,calls))
    fit_sec=time.perf_counter()-fit_begin
    old=previous.reference_rgb(BASE_RED,frames.shape)
    after=old.copy(); proxies=[frames.copy(),frames.copy()]
    scores={}; movement={}
    diagnostic=set(i+d for i in HOLDOUT for d in (-1,0,1))
    render_begin=time.perf_counter()
    for i in range(len(frames)):
        coordinates=coordinate_field(track[i],i,frames.shape[1:3],car[i])
        roi=(support[i]>.001)
        p,coeff,_,_=trained[1]
        curved=fields(coordinates[roi],p)
        silver,red=silver_and_red(curved,coeff,rgb)
        # Match the observed silver exposure locally before subtracting the
        # virtual silver. Avoid negative diffuse channels on dark source pixels
        # and do not treat the proxy's imperfect exposure as a paint signal.
        exposure=(linear[i][roi]@ref.LUMA+.018)/(silver@ref.LUMA+.018)
        gain=np.clip(exposure,.28,2.35)[:,None]
        target=np.maximum(.20*linear[i][roi],np.clip(linear[i][roi]+gain*(red-silver),0,1))
        alpha=np.clip(support[i][roi]*.94,0,1)[:,None]
        new=ref.to_linear(old[i][roi].astype(np.float32)/255.)*(1.-alpha)+target*alpha
        after[i][roi]=np.rint(ref.to_rgb(new)*255).astype(np.uint8)
        if i not in diagnostic:
            continue
        scores[str(i)]={}
        for j,label in enumerate(('planar','curved')):
            if j==0:
                b,_,_,_=trained[j]
                values,_=silver_and_red(fields(coordinates[roi],b,True),trained[j][1],rgb)
            else:
                values=silver
            pred=linear[i].copy()
            pred[roi]=np.clip(values,0,1)
            proxies[j][i][roi]=np.rint(ref.to_rgb(pred[roi])*255).astype(np.uint8)
            scores[str(i)][label]={name:panel_stats(linear[i]@ref.LUMA,pred@ref.LUMA,
                                                   (panel_maps[name][i]>.43)&(support[i]>.53)) for name in PANELS}
    render_sec=time.perf_counter()-render_begin
    for label in ('planar','curved'):
        movement[label]={}
        for part in PANELS:
            errors=[]
            for i in HOLDOUT:
                a,b=[scores[str(t)][label][part] for t in (i-1,i+1)]
                if a and b:
                    fitted=np.asarray(b['highlight_xy'])-a['highlight_xy']
                    observed=np.asarray(b['source_highlight_xy'])-a['source_highlight_xy']
                    errors.append(float(np.linalg.norm(fitted-observed)))
            movement[label][part]=float(np.mean(errors)) if errors else None
    if not np.array_equal(after[support==0],old[support==0]):
        raise ArithmeticError('Outside-paint reference pixels changed.')
    for name in ('red-reference.mp4','reference-144.mp4'):
        file=out/name
        if file.exists():
            file.unlink()
    ref.write_reference(out/'red-reference.mp4',after)
    ref.encode(out/'reference-144.mp4',after)
    np.savez_compressed(out/'masks.npz',paint=support.astype(np.float16))
    evidence(frames,*proxies,after,track,scores,out/'physical-evidence.jpg')
    metrics={label:{part:table([scores[str(i)][label][part] for i in HOLDOUT]) for part in PANELS}
             for label in ('planar','curved')}
    overview={name:table([scores[str(i)][name][k] for i in HOLDOUT for k in PANELS]) for name in ('planar','curved')}
    comparative=(overview['curved']['highlight_overlap_iou']>overview['planar']['highlight_overlap_iou'] and
                 overview['curved']['luma_mae_linear']<overview['planar']['luma_mae_linear'])
    receipt={'master_sha256':sha,'existing_red_reference_sha256':ref.digest(BASE_RED),
             'master_geometry_material_masks':fingerprints,'held_out_frames':HOLDOUT,'excluded_neighbor_radius':5,
             'held_out_motion_pairs':[[i-1,i+1] for i in HOLDOUT], 'trained_frames':train_frames,'training_pixels':len(x),
             'calibrated_illumination_linear_rgb_basis':rgb.tolist(),
             'retained_against_flat_baseline':bool(comparative),'held_out_part_summary':metrics,
             'held_out_overall_summary':overview,'held_out_highlight_motion_error_px':movement,
             'held_out_per_frame':scores,
             'fit_methods':{label:dict(parameters=p.tolist(),coefficients=weights.tolist(),objective=error,evaluations=calls)
                            for label,(p,weights,error,calls) in zip(('planar','curved'),trained,strict=True)},
             'timing_seconds':{'fit':round(fit_sec,3),'render_144':round(render_sec,3),'total_including_encoding':round(time.perf_counter()-started,3)},
             'red_reference_padded_sha256':ref.digest(out/'red-reference.mp4'),'source_regions_unchanged_before_encoding':True,
             'target_support_pixels':int(np.sum(support>.0)), 'no_new_H3_generation':True,
             'target_exposure_compensation':'Before differencing, scale the synthetic red/silver response by the ratio of mastered and modeled silver luminance, bounded .28–2.35. A toe floor preserves residual colored illumination in deep shadow.',
             'note':'2.5D fitted normal and environment proxy regulated by the existing master, sign-aligned original lighting only. Silver proxy must be checked on held out footage, RGB red is VAE-input experiment and not a finished result.'}
    ref.dump(out/'silver-validation.json',receipt)
    print(json.dumps({'metrics':metrics,'time':receipt['timing_seconds'],'retained':comparative},ensure_ascii=False,indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=DEFAULT_OUT)
    main(cli.parse_args().out)

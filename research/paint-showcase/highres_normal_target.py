"""Test a tracked 2.5D door surface and a bounded clearcoat illumination cue."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import guided_highres as high
import material_target as material
from parts import ANCHORS, component

REF = high.ref
OUT = high.WORK.parent/'highres-normal-source'
BASE = high.WORK.parent/'highres-ref2va'
TRACK = high.prior.STRUCTURE
TEST = (64,104,134)
PARAMETERS = (
    (.34,.43,.10),(.39,.44,.11),(.44,.42,.11),(.47,.41,.105),
    (.42,.47,.09),(.48,.46,.075),(.53,.44,.11),(.36,.39,.088),
)
HORIZONS = (-.35,-.20,-.07,.07,.21)


def smooth_area(value, region, radius):
    mass = REF.gaussian(region,radius)
    return np.divide(REF.gaussian(value*region,radius),mass,out=value.copy(),where=mass>.04)


def side_coordinates(box, index, door, shape):
    """Map the tracked camera-space panel between wheelbase, shoulder and sill."""
    h,w = shape
    yy,xx = np.mgrid[:h,:w].astype(np.float32)
    x0,y0,x1,y1 = box
    length, height = x1-x0,y1-y0
    origin, scales = np.array([x0,y0]),np.array([length,height])
    front, rear = (component(ANCHORS,j,index) for j in (1,2))
    loc_front,loc_rear = origin+scales*front[:2],origin+scales*rear[:2]
    axle = max(12.,float(loc_front[0]-loc_rear[0]))
    shoulder = origin+scales*component(ANCHORS,6,index)
    top = np.interp(xx[0],shoulder[:,0],shoulder[:,1]).astype(np.float32)
    glass = origin+scales*component(ANCHORS,0,index)
    order = np.argsort(glass[-3:,0])
    bottom = glass[-3:][order]
    glass_y = np.interp(xx[0],bottom[:,0],bottom[:,1])
    a = (xx[0]>=bottom[0,0])&(xx[0]<=bottom[-1,0])
    # A small bounded correction keeps the surface beneath the actual
    # window, without declaring pixel-detailed geometry at the window seam.
    top[a] = np.maximum(top[a],np.minimum(top[a]+2.,glass_y[a]+1.))
    actual = door>.27
    found = actual.sum(axis=0)>=3
    where = np.flatnonzero(found)
    if not len(where):
        raise ValueError('No side support for this frozen frame')
    lower_at = np.max(np.where(actual,yy,0),axis=0)
    sill = np.interp(xx[0],where,lower_at[where]).astype(np.float32)
    smooth_width = max(1.2,.023*length)
    sill = cv2.GaussianBlur(sill[None],(0,0),smooth_width)[0]
    panel_height = np.maximum(sill-top,6.)
    u = (xx-loc_rear[0])/axle
    v = (yy-top[None])/panel_height[None]
    # A moving estimated view direction. The projected wheelbase changes
    # with yaw, while the near wheel's apparent height provides scale.
    wheel_diameter = max(8.,float(2*front[3]*height))
    side = np.clip((axle/wheel_diameter-1.06)/2.0,0.,1.)
    yaw = .94-.51*side
    look = np.array([np.sin(yaw),.22,np.cos(yaw)],np.float32)
    look /= np.linalg.norm(look)
    return u.astype(np.float32),v.astype(np.float32),look


def reflection(u,v,view,parameters):
    """Analytic parabolic cross-section with longitudinal curvature and twist."""
    bend,peak,twist = parameters
    s = np.clip(u,-.12,1.13)
    t = np.clip(v,-.22,1.20) - peak - twist*(s-.5)
    bump = .81+.19*np.sin(np.pi*s)
    du = -.19*np.pi*bend*np.cos(np.pi*s)*t**2 + 2.*bend*bump*twist*t-.29*(s-.50)
    dv = -2.*bend*bump*t + .055*np.sin(2.*np.pi*s)
    normal = np.stack((-du/2.44,dv/.65,np.ones_like(u)),axis=-1)
    normal /= np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1e-6)
    dot = np.maximum(np.sum(normal*view,axis=-1),0.)
    ray = 2.*dot[...,None]*normal-view
    return normal.astype(np.float32),ray.astype(np.float32),dot.astype(np.float32)


def light_basis(ray,dot,horizon):
    altitude = ray[...,1] - horizon
    sky = REF.smoothstep(altitude,-.18,.16)
    warm = np.exp(-.5*(altitude/.145)**2) * (.62+.38*REF.smoothstep(ray[...,0],-.85,-.35))
    clear = .19+.81*(1.-dot)**3
    slope = np.clip(ray[...,0]+1.,0.,2.)
    return np.stack((np.ones_like(sky),sky,warm,clear,slope),axis=-1)


def fit(samples, marks):
    uu = np.concatenate([s[0] for s in samples])
    vv = np.concatenate([s[1] for s in samples])
    view = np.concatenate([s[2] for s in samples])
    truth = np.concatenate(marks)
    best = None
    for params in PARAMETERS:
        _,ray,dot = reflection(uu,vv,view,params)
        for h in HORIZONS:
            basis = light_basis(ray,dot,h)
            damp = np.diag(np.asarray([1e-5,.012,.013,.09,.04])*len(truth))
            coeff = np.linalg.solve(basis.T@basis+damp,basis.T@truth)
            predicted = basis@coeff
            error = float(np.mean((truth-predicted)**2))
            if best is None or error<best[0]:
                best = (error,params,h,coeff)
    return best


def masked_corr(a,b):
    if len(a)<30 or min(np.std(a),np.std(b))<1e-5:
        return None
    return float(np.corrcoef(a,b)[0,1])


def environment(frame, rays, strength):
    """A coarse view-dependent sky/horizon/ground environment from the mother."""
    y = rays[...,1]
    frame = frame.astype(np.float32)/255.
    sky = np.median(frame[18:53,25:355],axis=(0,1))
    road = np.median(frame[222:248,32:360],axis=(0,1))
    sky = REF.to_linear(np.clip(sky,0.,1.))
    road = REF.to_linear(np.clip(road,0.,1.))
    horizon = np.array([.49,.227,.057],np.float32)
    s = REF.smoothstep(y,-.10,.22)
    glint = np.exp(-.5*((y+.045)/.178)**2)*(.73+.27*REF.smoothstep(rays[...,0],-.85,-.27))
    color = (road[None,None]*(1.-s[...,None])+sky[None,None]*s[...,None])
    color = color*(1.-.52*glint[...,None])+horizon[None,None]*.52*glint[...,None]
    return color*(.46+.54*strength[...,None]),glint


def native(frame):
    return cv2.resize(frame,(high.W,high.H),interpolation=cv2.INTER_LINEAR)


def render(before,frame,rays,dot,prediction,gate,u,v):
    """Isolate a small material response; retain source occlusion and highlights."""
    reflected,glint = environment(frame,rays,(1.-dot)**2)
    # Use across-panel variation relative to a smooth, per-row reference.
    # This removes broad exposure changes already supplied by the real clip.
    model_luma = reflected@REF.LUMA
    broad = smooth_area(model_luma,gate,7.6)
    amount = np.clip(model_luma-broad,-.080,.080)
    shape = np.clip(prediction-smooth_area(prediction,gate,7.1),-.115,.115)
    illumination = native(amount*.75+shape*.31)
    hot = native(glint)
    form_dark = native(np.clip(-shape*4.5,0.,.36) * REF.smoothstep(v,.24,.65) *
                       (1.-REF.smoothstep(v,.87,1.06)) * REF.smoothstep(u,.02,.19) *
                       (1.-REF.smoothstep(u,.84,.98)))
    in_scope = native(gate)
    rgb = before.astype(np.float32)/255.
    level = (rgb@REF.LUMA)*255.
    avg = REF.gaussian(level,3.4)
    lowest = level<10.0
    real_glint = (level>135.)|((level-avg)>20.)
    soft = REF.smoothstep(level,10.,24.)*(1.-REF.smoothstep(level,86.,134.))
    in_scope *= soft*(1.-REF.smoothstep(level-avg,12.,20.))
    in_scope[lowest|real_glint] = 0.
    linear = REF.to_linear(rgb)
    gray = linear@REF.LUMA
    # Physically estimated environment variation, bounded relative to
    # the existing reflectance. No additional invented bright edges.
    tone = np.clip(1.+(illumination*.98/(gray+.056))-.34*form_dark,.68,1.21)
    partly_warm = REF.smoothstep((rgb[...,1]-rgb[...,2])*255.,1.,19.)*hot
    strength = in_scope*(.72+.28*partly_warm)
    target = material.rounded(REF.to_rgb(np.clip(linear*(1.+strength*(tone-1.))[...,None],0.,1.)))
    target[in_scope==0] = before[in_scope==0]
    return target,in_scope,lowest|real_glint


def evidence(path,silver,base,new,normal,shape,matte):
    canvas = Image.new('RGB',(1600,716),'#eef4f6')
    draw = ImageDraw.Draw(canvas)
    font = material.codec.font
    draw.text((16,12),'同母版 2.5D 门板曲面 · 原生分辨率反光参考',font=font(33,True),fill='#173745')
    draw.text((16,59),'轮毂、肩线、窗线约束粗略形状，法线及白模光照为估计结果。右列是 VAE 输入对照。',font=font(18),fill='#385a6e')
    names = ('银灰母版与拟合范围','估计法线色彩','估计白模反光','原生试片 / 控制','带法线变化的参考')
    for j,label in enumerate(names):
        draw.text((16+317*j,93),label,font=font(19,True),fill='#183947')
    for row,i in enumerate(TEST):
        m = matte[i].astype(np.float32)
        y,x = np.nonzero(m>.085)
        if not len(x):
            raise ValueError('No editable paint for a focal frame')
        box = (max(0,int(x.min())-44),max(0,int(y.min())-66),min(high.W,int(x.max())+98),min(high.H,int(y.max())+64))
        silver_rgb = native(silver[i]).astype(np.float32)
        a = .52*m[...,None]
        silver_view = np.rint(silver_rgb*(1.-a)+a*np.array([62,222,149])).astype(np.uint8)
        normals = (.5+.5*normal[i])*255.
        band = m>.085
        normal_view = np.where(band[...,None],native(normals),26.)
        white = native(np.repeat(shape[i,...,None],3,axis=-1))*239.
        white_view = np.where(band[...,None],white,26.)
        for j,picture in enumerate((silver_view,normal_view,white_view,base[i],new[i])):
            rgb = np.rint(np.clip(picture,0,255)).astype(np.uint8)
            section = Image.fromarray(rgb).crop(box)
            k = min(302/section.width,166/section.height)
            section = section.resize((round(k*section.width),round(k*section.height)),Image.Resampling.LANCZOS)
            canvas.paste(section,(16+317*j,123+192*row))
        draw.text((16,294+192*row),f'{i/24:.2f} 秒',font=font(16),fill='#385a6e')
    canvas.save(path,quality=94,subsampling=0)


def run(out,source_file):
    out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    proof = json.loads((source_file.parent/'lineage.json').read_bytes())
    master_sha = REF.digest(material.MASTER)
    guide = high.prior.WORK/'guided-fields.npz'
    guard_proof = json.loads((guide.parent/'guides.json').read_bytes())
    tracks = json.loads(TRACK.read_bytes())
    if (proof['selected_picture_sha256']!=REF.digest(source_file) or proof['master_sha256']!=master_sha
            or proof.get('h3_direct_used_as_input') is not False or tracks['h3_master_sha256']!=master_sha
            or guard_proof['tracked_fields_sha256']!=REF.digest(guide) or guard_proof['master_sha256']!=master_sha):
        raise ValueError('Normal fit must have the verified frozen mother and registered material masks')
    base = high.read(source_file)
    silver,_,hood,shoulder,door,_,core,_,_ = material.tracking.source_state()
    with np.load(guide,allow_pickle=False) as fields:
        rear = fields['rear_guard']>0
        alpha = fields['alpha'].astype(np.float32)
    surface = REF.smoothstep(np.maximum(shoulder,door),.18,.54)*alpha
    surface *= (1.-REF.smoothstep(core,.035,.48))*(1.-REF.smoothstep(hood,.24,.72))
    surface[rear] = 0.
    coordinates,training,observed = [],[],[]
    for i,(f,frame) in enumerate(zip(tracks['frame_observations'],silver,strict=True)):
        u,v,look = side_coordinates(f['track_box'],i,door[i],frame.shape[:2])
        admit = (u>.075)&(u<.97)&(v>-.21)&(v<1.07)
        surface[i] *= admit.astype(np.float32)
        surface[i] *= REF.smoothstep(u,.055,.14)*(1.-REF.smoothstep(u,.88,1.))
        coordinates.append((u,v,look))
        if i%5 or min(abs(i-f) for f in TEST)<=6:
            continue
        y = (frame.astype(np.float32)@REF.LUMA)/255.
        coarse = smooth_area(y,surface[i],3.9)
        point = np.flatnonzero(surface[i].ravel()>.31)[::13]
        if len(point):
            training.append((u.ravel()[point],v.ravel()[point],np.broadcast_to(look,(len(point),3))))
            observed.append(coarse.ravel()[point])
    error,params,horizon,coeff = fit(training,observed)
    normal = np.empty((*silver.shape[:-1],3),np.float16)
    white = np.empty(silver.shape[:-1],np.float16)
    new = base.copy()
    native_mask = np.empty(base.shape[:-1],np.float16)
    validation = {}
    for i,(frame,(u,v,look)) in enumerate(zip(silver,coordinates,strict=True)):
        n,r,dot = reflection(u,v,look,params)
        approximate = np.clip(light_basis(r,dot,horizon)@coeff,0,1).astype(np.float32)
        edited,mask,protected = render(base[i],frame,r,dot,approximate,surface[i],u,v)
        guard = native(rear[i].astype(np.float32))>.0
        edited[guard] = base[i,guard]
        mask[guard] = 0.
        new[i] = edited
        normal[i],white[i],native_mask[i] = n,approximate,mask
        if np.any(new[i,native_mask[i]==0]!=base[i,native_mask[i]==0]) or np.any(new[i,protected]!=base[i,protected]):
            raise ValueError('Edited reference escaped its protected scope')
        if i in TEST:
            image = (frame.astype(np.float32)@REF.LUMA)/255.
            active = surface[i]>.33
            delta = (edited.astype(np.float32)-base[i])@REF.LUMA
            focal = mask>.25
            validation[str(i)] = {'heldout_silver_luma_pearson':masked_corr(approximate[active],smooth_area(image,surface[i],3.9)[active]),
                'supported_silver_pixels':int(active.sum()),'native_pixels_changed':int(np.count_nonzero(np.any(edited!=base[i],axis=-1))),
                'native_local_mean_abs_luma_delta':float(np.abs(delta[focal]).mean()) if np.any(focal) else None,
                'native_local_p10_p90_luma_delta':np.percentile(delta[focal],(10,90)).round(4).tolist() if np.any(focal) else []}
    flow = REF.flow_maps(silver)
    velocity = []
    for i in range(1,len(normal)):
        mx,my,good = flow[i,i-1]
        across = cv2.remap(surface[i-1],mx,my,cv2.INTER_LINEAR)
        use = good&(surface[i]>.4)&(across>.4)
        if np.count_nonzero(use)<20:
            continue
        previous_normal = cv2.remap(normal[i-1].astype(np.float32),mx,my,cv2.INTER_LINEAR)
        raw = np.sum(normal[i].astype(np.float32)*previous_normal,axis=-1)/np.maximum(np.linalg.norm(previous_normal,axis=-1),1e-6)
        velocity.append(float(np.percentile(np.rad2deg(np.arccos(np.clip(raw[use],-1.,1.))),90)))
    chronology = {'evaluated_adjacent_frame_pairs':len(velocity),'p95_frame_p90_normal_angle_degrees':float(np.percentile(velocity,95)) if velocity else None}
    passing = (all(v['heldout_silver_luma_pearson'] is not None and v['heldout_silver_luma_pearson']>.40 for v in validation.values())
               and len(velocity) >= 120 and chronology['p95_frame_p90_normal_angle_degrees'] < 7.5)
    effect = all(v['native_local_mean_abs_luma_delta'] is not None and v['native_local_mean_abs_luma_delta'] >= 3.
                 for v in validation.values())
    diag = out/'focus.jpg'
    evidence(diag,silver,base,new,normal.astype(np.float32),white.astype(np.float32),native_mask)
    maps = out/'masks.npz'
    np.savez_compressed(maps,normal=native_mask,surface_normals=normal,white=white)
    assets = {}
    if passing and effect:
        for name,picture in (('neutral',base),('normal',new)):
            media = out/f'{name}.mp4'
            high.output(media,picture,0,tail=14)
            assets[name] = {'sha256':REF.digest(media),'rgb_before_encoding_sha256':hashlib.sha256(picture).hexdigest()}
    metadata = {'method':'tracked projected side-panel cross-section with reflected view rays and a measured-scene environment',
        'master_sha256':master_sha,'native_source_sha256':proof['selected_picture_sha256'],
        'native_lineage_sha256':REF.digest(source_file.parent/'lineage.json'),'h3_direct_used_as_input':False,
        'fixed_silver_tracking_sha256':REF.digest(TRACK),'tracked_fields_sha256':REF.digest(guide),
        'survey':'Approximate normal field, not a surveyed 3D geometry. Fit silver luma on sparse non-held-out samples only.',
        'parametric_shape':list(params),'horizon':horizon,'fit_coefficients':coeff.tolist(),'training_mse':error,
        'training_pixel_count':int(sum(len(x) for x in observed)),'heldout_frames':list(TEST),'heldout':validation,
        'motion_stability':chronology,'geometry_checks_passed':passing,'native_effect_checks_passed':effect,
        'guide_usage':'Measured sky/road color from frozen silver only. The horizon color is a fixed modeling assumption.',
        'reference_sha256s':{k:v['sha256'] for k,v in assets.items()},'variants':assets,
        'pre_encode_mask_sha256':REF.digest(maps),'figure_sha256':REF.digest(diag),
        'outside_matte_rgb_changed_before_encode':0,'native_resolution':[high.W,high.H],'codec':'H.264 qp 0 yuv420p 576x384 24fps 158 frames'}
    REF.dump(out/'receipt.json',metadata)
    print(json.dumps({k:metadata[k] for k in ('heldout','motion_stability','geometry_checks_passed','native_effect_checks_passed')},indent=2),flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=OUT)
    cli.add_argument('--source',type=Path,default=BASE/'red.mp4')
    args = cli.parse_args()
    run(args.out.resolve(),args.source.resolve())

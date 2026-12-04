"""Measure one physically visible rim with foreground and a separately observed road."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / '.runtime/cross-master-followup/wheel'
sys.path.insert(0, str(ROOT / 'research/three-case-followup/wheel'))
import preflight

N, WIDTH, HEIGHT = 144, 576, 384
WHEELS = ('rear', 'front')

THRESHOLDS = {
    'clear_front_frames_at_least': 84,
    'clear_rim_pairs_with_independent_road_at_least': 28,
    'same_direction_fraction_at_least': .90,
    'absolute_median_signed_step_difference_degrees_at_most': 5.,
    'minimum_eligible_pairs_per_speed_window': 8,
    'min_speed_window_ratio': 1.25,
    'frames_substantially_occluded_at_least': 5,
    'substantial_foreground_face_share_at_least': .15,
    'minimum_measurable_steps_on_each_side_of_occlusion': 5,
    'minimum_contact_observations': 5,
    'contact_dist_at_most_px': 3.,
    'old_rim_min_x_radius_for_positive_evidence_px': 16.,
    'original_spoke_min_step_rad': .045,
    'observed_road_min_step_rad': .045,
}
OLD = preflight.screen.old
MOTION = preflight.screen.motion
INNER_PAIR = {"radius_fraction": [.25, .63], "angular_samples": 144,
              "minimum_fivefold_amplitude_luma": .40, "minimum_tenfold_amplitude_luma": .65,
              "max_fork_phase_residual_rad": .12}


def masks_for(marks):
    visibility = np.ones((N,2), dtype=bool)
    foreground = np.zeros((N,HEIGHT,WIDTH), dtype=np.uint8)
    for side, indices in marks['frames_with_unmeasurable_original_spoke_face'].items():
        if side not in WHEELS or any(i < 0 or i >= N for i in indices):
            raise ValueError('Visibility exclusions must target original near-side source frames.')
        visibility[indices,WHEELS.index(side)] = False
    for mark in marks['foreground_protection']:
        if not 0 <= mark['start_frame'] <= mark['end_frame'] < N:
            raise ValueError('A foreground matte spans only existing source frames.')
        ends = np.asarray([mark['polygon'],mark.get('polygon_end',mark['polygon'])], dtype=float)
        if (ends.ndim != 3 or ends.shape[1] < 3 or ends.shape[2] != 2
                or not ((0 <= ends) & (ends <= 1)).all()):
            raise ValueError('Foreground polygons must use normalized picture positions.')
        for i in range(mark['start_frame'],mark['end_frame']+1):
            polygon = np.rint(preflight.screen.old.polygon(mark,i)).astype(np.int32)
            cv2.fillPoly(foreground[i],[polygon],255)
    return visibility, foreground


def inner_signals(gray, rows):
    angle = np.arange(INNER_PAIR["angular_samples"], dtype=np.float32)[None] * (2*np.pi/INNER_PAIR["angular_samples"])
    radii = np.linspace(*INNER_PAIR["radius_fraction"], 22, dtype=np.float32)[:,None]
    u,v=radii*np.cos(angle),radii*np.sin(angle)
    moments=[]
    for image,row in zip(gray,rows,strict=True):
        pose=row['front']
        cx,cy=pose['center']; rx,ry=pose['axes']
        ring=cv2.remap(image.astype(np.float32),cx+rx*u+pose['lean']*ry*v,cy+ry*v,cv2.INTER_LINEAR)
        moments.append([np.mean(ring*np.exp(1j*scale*angle)) for scale in (5,10)])
    return np.asarray(moments)


def inner_steps(moments):
    deltas = np.angle(moments[1:] * np.conj(moments[:-1]))
    fork = deltas[:,0] / 5
    blade = deltas[:,1] / 10
    period = 2*np.pi/10
    selected = blade + np.rint((fork-blade)/period)*period
    strength = np.minimum(np.abs(moments[:-1]),np.abs(moments[1:]))
    valid=(strength[:,0]>=INNER_PAIR["minimum_fivefold_amplitude_luma"]) & (strength[:,1]>=INNER_PAIR["minimum_tenfold_amplitude_luma"])
    valid &= abs(fork-selected)<=INNER_PAIR["max_fork_phase_residual_rad"]
    return np.where(valid,selected,np.nan)


def geometry(frames, notes):
    visible, foreground = masks_for(notes)
    tracked=notes.get('tracked_wheel','front')
    if tracked not in WHEELS:
        raise ValueError('Declare which physical wheel the camera actually sees.')
    column=WHEELS.index(tracked)
    estim = np.asarray(notes['front_tire_ellipses'],dtype=float)
    times = np.asarray(notes['anchor_frames'])
    if estim.shape!=(len(times),4) or (times[0],times[-1])!=(0,143) or not np.all(np.diff(times)>0):
        raise ValueError('Independent measured wheel outlines need fixed actual picture endpoints.')
    dense = np.column_stack([np.interp(np.arange(N),times,value) for value in estim.T])
    gray = np.stack([cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in frames])
    yy,xx=np.indices((HEIGHT,WIDTH),dtype=np.float32)
    road_limits=np.column_stack([np.interp(np.arange(N), times,value) for value in np.asarray(notes['road_plane_y_top_to_bottom']).T])
    cover=[]
    armed=[]
    guesses=[]
    for i,(cx,cy,rx,ry) in enumerate(dense):
        in_face=(xx-cx)**2/(rx*.79)**2+(yy-cy)**2/(ry*.76)**2<=1
        cut=float(np.count_nonzero(foreground[i][in_face])/np.count_nonzero(in_face))
        cover.append(cut)
        if visible[i,column] and cut < .05:
            armed.append(i)
            fitted=OLD.fit_rim(gray[i].astype(np.float32),np.float32((cx,cy,.76*rx,.76*ry,0.)))
            guesses.append(fitted)
    if len(armed)<30:
        raise ValueError('This physical source has too few clear independently trackable front-wheel outlines.')
    fitted=np.column_stack([np.interp(np.arange(N),armed,values) for values in np.asarray(guesses).T])
    smooth=cv2.GaussianBlur(fitted,(1,7),0,sigmaY=1.28,borderType=cv2.BORDER_REPLICATE)
    rows=[]
    masks=[]
    for i,(rim,tire) in enumerate(zip(smooth,dense,strict=True)):
        cx,cy,rx,ry,lean=map(float,rim)
        foot_y=float(tire[1]+tire[3]);foot_x=float(tire[0]); bottom_plane,top_plane=road_limits[i][::-1]
        lip=float(OLD.rim_score(gray[i].astype(np.float32),np.float32(rim)[None])[0])
        good=bool(i in armed and rx>=THRESHOLDS['old_rim_min_x_radius_for_positive_evidence_px'] and lip>preflight.screen.MIN_RIM_CONTRAST
                  and foot_y-cy-ry>3.)
        row={'center':[cx,cy],'axes':[rx,ry],'lean':lean,'tire_contact':[foot_x,foot_y],'visible':good,
             'rim_lip_contrast':lip,'tire_ellipse':tire.tolist(),'foreground_covered_rim_estimate':cover[i]}
        rows.append({'frame':i,'front':row,'rear':row.copy()})
        # Road plane below the body and above any nearer change of plane
        # (curb, planter, floating earth). None of the axle texture can vote.
        side_road = (xx < cx - .3 * rx) if tracked=='front' else (xx > cx + .3 * rx)
        beyond_untouched_vehicle = side_road | (yy >= foot_y + .63 * tire[3])
        road = ((yy >= max(top_plane, foot_y + 2)) & (yy <= bottom_plane) & beyond_untouched_vehicle
                & (xx >= 6) & (xx < WIDTH - 6))
        fore=cv2.dilate(foreground[i],np.ones((7,7),dtype=np.uint8))>0
        masks.append(np.where(road&~fore,255,0).astype(np.uint8))
    return gray,rows,masks,foreground


def physical(gray, rows, masks, mode, stride):
    steps = range(0, N, stride)
    source_rows = [rows[i] for i in steps]
    if mode=='inner-fork':
        optic=inner_steps(inner_signals(gray[::stride],source_rows))
    else:
        full=MOTION.original_spoke_check(gray[::stride],source_rows)['front']['observations']
        optic=np.array([o['best_step_rad'] if o['resolvable'] else np.nan for o in full])
    records=[]
    for index,(i,j) in enumerate(zip(steps[:-1],steps[1:],strict=True)):
        a,b=rows[i]['front'],rows[j]['front']
        if not (a['visible'] and b['visible']):
            continue
        lo,hi=i,j
        p,q=np.array([[rows[k]['front']['tire_contact'][0],rows[k]['front']['tire_contact'][1]] for k in (lo,hi)], dtype=float)
        trans,count,inliers,error=MOTION.road_transform(gray[lo],gray[hi],masks[lo],masks[hi],p[None])
        if trans is None or error is None or error>.55:
            continue
        dev=q-cv2.perspectiveTransform(p[None,None],trans)[0,0]
        radius=MOTION.tire_tangent_radius(a,np.array([1.,0.]))
        road_rate=float(dev[0]/radius)
        angle=float(optic[index]) if np.isfinite(optic[index]) else None
        valid=angle is not None and abs(angle)>=THRESHOLDS['original_spoke_min_step_rad'] and abs(road_rate)>=THRESHOLDS['observed_road_min_step_rad']
        records.append({'frame':i,'actual_road_endpoints':[lo,hi],'road_features':int(count),'road_inliers':int(inliers),
                        'road_median_reprojection_error':float(error),'near_front_road_displacement_px':float(dev[0]/(hi-lo)),
                        'near_front_road_step_rad':road_rate,'original_rim_step_rad':angle,
                        'spoke_has_independent_road_also':valid,'same_rotation_direction':bool(angle*road_rate>0) if valid else None})
    return records


def comparisons(notes,observations,rows):
    pre=[r for r in observations if r['spoke_has_independent_road_also']]
    same=sum(r['same_rotation_direction'] for r in pre)
    speed=[]
    for a,b in notes['speed_comparison_periods']:
        available=[r for r in observations if a<=r['frame']<b and abs(r['near_front_road_step_rad'])>=THRESHOLDS['observed_road_min_step_rad']]
        speeds=[abs(r['near_front_road_step_rad']) for r in available]
        speed.append({'frames':[a,b],'n':len(speeds),'median_absolute_rate_rad_per_display_pair':float(np.median(speeds)) if speeds else None})
    rates=[v['median_absolute_rate_rad_per_display_pair'] for v in speed]
    ratio=max(rates)/min(rates) if len(rates)==2 and all(rates) else None
    first, last = notes['primary_occlusion_interval']
    before=sum(r['frame']<first and r['same_rotation_direction'] for r in pre)
    after=sum(r['frame']>last and r['same_rotation_direction'] for r in pre)
    cover=[p['frame'] for p in rows if p['front']['foreground_covered_rim_estimate']>=THRESHOLDS['substantial_foreground_face_share_at_least']]
    audits=notes['same_frame_front_contact_audit']
    contact=[]
    for v in audits:
        if v['visible']:
            a,b=[np.asarray(v[k],dtype=float) for k in ('tire_bottom_xy','road_touch_xy')]
            contact.append({'frame':v['frame'],'visible':True,'pixel_dist':float(np.linalg.norm(a-b))})
        else:
            assert v.get('foreground_provenance')
            contact.append({'frame':v['frame'],'visible':False,'foreground_provenance':v['foreground_provenance']})
    measured=[x['pixel_dist'] for x in contact if x['visible']]
    criteria={'clear_frame_coverage':sum(p['front']['visible'] for p in rows)>=THRESHOLDS['clear_front_frames_at_least'],
              'independent_after_and_before_occlusion':min(before,after)>=THRESHOLDS['minimum_measurable_steps_on_each_side_of_occlusion'],
              'joint_source_angle_and_road':len(pre)>=THRESHOLDS['clear_rim_pairs_with_independent_road_at_least'] and same/len(pre)>=THRESHOLDS['same_direction_fraction_at_least'],
              'substantial_photographed_occlusion':len(cover)>=THRESHOLDS['frames_substantially_occluded_at_least'] and any(first<=i<=last for i in cover),
              'unequal_speed_windows':ratio is not None and ratio>=THRESHOLDS['min_speed_window_ratio'] and min(v['n'] for v in speed)>=THRESHOLDS['minimum_eligible_pairs_per_speed_window'],
              'observed_tire_footprints':len(measured)>=THRESHOLDS['minimum_contact_observations'] and max(measured)<=THRESHOLDS['contact_dist_at_most_px']}
    return {'source_pass':all(criteria.values()),'gates':criteria,'visible_front':sum(p['front']['visible'] for p in rows),
            'independent_road_pairs':len(observations),'same_sign_and_total':[same,len(pre)],'occluded_frames':cover,
            'same_direction_before_after':[before,after],'primary_occlusion_interval':[first,last],'speed_ratio':ratio,'speed_periods':speed,'contact':contact,'all_steps':observations,
            'known_gate_scope':f"Only the near-side {notes.get('tracked_wheel','front')} rim is measured or later edited."}


def native_proof(input_path, receipt_path, plan_path):
    receipt=preflight.screen.read(receipt_path)
    plan=preflight.screen.read(plan_path)
    if (receipt['video_sha256']!=preflight.screen.sha(input_path) or receipt['reference_sha256']!=plan['reference_sha256']
            or receipt['anchor_sha256']!=plan['anchor_sha256'] or receipt['model']!='minimax_h3_ref2va_pruned_int8_convrot.safetensors'
            or receipt['denoise']!=plan['denoise'] or receipt['steps']!=4 or receipt['seed']!=plan['seed']
            or receipt.get('start_mode')!='video-latent' or not preflight.generation_isolation_verified(receipt)):
        raise ValueError('Original ModelArts native source, locked reference, or isolation receipt failed.')
    return {'native_receipt_sha256':preflight.screen.sha(receipt_path),'pre_registered_plan_sha256':preflight.screen.sha(plan_path),
            'checkpoint':receipt['model'],'takes': receipt['graph_count'], 'time_s':receipt['elapsed_s']}


def measure(source,annotations,out,receipt=None,plan=None,mode='full-ring'):
    cv2.setNumThreads(1)
    notes=preflight.screen.read(annotations)
    sha=preflight.screen.sha(source)
    if notes['actual_source_sha256']!=sha or notes['native_annotation_size']!=[576,384]:
        raise ValueError('Independent annotations do not describe the exact candidate pixels.')
    if not out.resolve().is_relative_to(WORK):
        raise ValueError('Only write into the current wheel work area.')
    out.mkdir(parents=True,exist_ok=True)
    clock=preflight.verify_timeline(source,N)
    if (clock['width'],clock['height'])!=(WIDTH,HEIGHT):
        raise ValueError('Native actual front-wheel evaluation needs the planned raster.')
    frames=preflight.decode(source,N,'null')
    gray,rows,mask,foreground=geometry(frames,notes)
    interval = notes.get('independent_capture_sample_step',1)
    if interval not in (1,2):
        raise ValueError('Measure at actual distinct capture slots in the signed frame chronology.')
    score=comparisons(notes,physical(gray,rows,mask,mode,interval),rows)
    report={'case_scope':'One captured near-side wheel, separately estimated road motion, visible source contacts and real foreground.',
            'tracked_physical_wheel':notes.get('tracked_wheel','front'),
            'source':sha,'frame_clock':clock,'locked_thresholds':THRESHOLDS,'annotations_sha256':preflight.screen.sha(annotations),
            'optical_method':mode,'locked_inner_fork_parameters':INNER_PAIR if mode=='inner-fork' else None,
            'independent_capture_sample_step_on_display_clock':interval,
            'visible_distinct_capture_slots':sum(p['front']['visible'] for p in rows[::interval]),
            'source_native_proof':native_proof(source,receipt,plan) if receipt and plan else None, **score}
    preflight.screen.write(out/'source-gate.json',report)
    preflight.screen.write(out/'front-wheel-poses.json',{'frames': rows})
    np.savez_compressed(out/'foreground-and-road.npz',foreground=foreground,road=np.stack(mask,axis=0))
    print({k:v for k,v in score.items() if k not in ('all_steps','contact')})


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    ap.add_argument('annotations',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--receipt',type=Path)
    ap.add_argument('--plan',type=Path)
    ap.add_argument('--optical',choices=('full-ring','inner-fork'),default='full-ring')
    args=ap.parse_args()
    if bool(args.receipt)!=bool(args.plan):
        ap.error('Pair generation receipt with original pre-run plan.')
    measure(args.source,args.annotations,args.out,args.receipt,args.plan,args.optical)

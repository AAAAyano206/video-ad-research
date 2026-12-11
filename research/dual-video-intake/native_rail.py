"""Align the original camera frames and recover confirmed surfaces beside the glazing."""
from __future__ import annotations

import subprocess

import cv2
import numpy as np

from rear_boundary import dilate
from rear_material_scope import component_masks, delta_distance


def registered_regions(source, vehicle, capture, first_frame):
    """Yield a twice-resolution crop sharing each delivery pixel's center."""
    width,height=1920,1080
    size=width*height*3
    filters=(f'trim=start_frame={first_frame}:end_frame={first_frame+len(source)},'
             'setpts=PTS-STARTPTS,scale=1920:1080:flags=lanczos')
    args=['ffmpeg','-nostdin','-v','error','-threads','3','-i',str(capture),'-an',
          '-vf',filters,'-fps_mode','passthrough','-frames:v',str(len(source)),
          '-pix_fmt','rgb24','-f','rawvideo','-']
    sift=cv2.SIFT_create(nfeatures=1300)
    matcher=cv2.BFMatcher()
    with subprocess.Popen(args,stdout=subprocess.PIPE) as process:
        try:
            for frame,mask in zip(source,vehicle,strict=True):
                payload=process.stdout.read(size)
                if len(payload)!=size:
                    raise ValueError('Native camera input ended before the delivery clip')
                captured=np.frombuffer(payload,np.uint8).reshape(height,width,3)
                proxy=cv2.resize(captured,(960,540),interpolation=cv2.INTER_AREA)
                a,ad=sift.detectAndCompute(cv2.cvtColor(proxy,cv2.COLOR_RGB2GRAY),None)
                b,bd=sift.detectAndCompute(cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY),None)
                pairs=[p for p,q in matcher.knnMatch(ad,bd,k=2) if p.distance<.68*q.distance]
                if len(pairs)<80:
                    raise ValueError('Too few native-to-delivery camera matches')
                left=np.float32([a[p.queryIdx].pt for p in pairs])
                right=np.float32([b[p.trainIdx].pt for p in pairs])
                mat,inliers=cv2.estimateAffinePartial2D(left,right,method=cv2.RANSAC,ransacReprojThreshold=1.)
                if mat is None or inliers.sum()<80:
                    raise ValueError('The native camera frame did not register')
                good=inliers[:,0]>0
                error=np.linalg.norm(left[good]@mat[:,:2].T+mat[:,2]-right[good],axis=1)
                x,y,w,h=cv2.boundingRect(mask.astype(np.uint8))
                box=np.s_[max(0,y-8):min(frame.shape[0],y+h+8),max(0,x-8):min(frame.shape[1],x+w+8)]
                ys,xs=box
                mat[:,2]=2.*(mat[:,2]-[xs.start,ys.start])+.5
                focused=cv2.warpAffine(captured,mat,(2*(xs.stop-xs.start),2*(ys.stop-ys.start)),
                                       flags=cv2.INTER_CUBIC)
                yield box,focused,int(good.sum()),float(np.median(error))
            if process.stdout.read(1):
                raise ValueError('Unexpected extra native camera frames')
        finally:
            process.stdout.close()
            if process.wait(timeout=20):
                raise RuntimeError('Unable to decode the original camera clip')


def visible_lower_rail(native, rear, scale):
    """Find the long glass-to-metal edge above the painted tailgate lip."""
    height, width = rear.shape
    columns = np.flatnonzero(rear.sum(axis=0) >= max(5., 10.*scale))
    visible = np.zeros((height, width), bool)
    if len(columns) < 15:
        return visible
    indices = np.arange(height)[:, None]
    predicted = np.where(rear[:, columns], indices, 0).max(axis=0)
    center = 2*predicted+1
    radius = max(6, round(8*scale))
    offsets = np.arange(-radius,radius+1)
    positions = np.clip(center[:,None]+offsets[None,:],4,2*height-5)
    lab = cv2.cvtColor(native,cv2.COLOR_RGB2LAB).astype(np.float32)
    smooth = cv2.GaussianBlur(lab,(0,0),.85)
    xs=2*columns+1
    above=(smooth[positions-3,xs[:,None]]+smooth[positions-2,xs[:,None]])*.5
    below=(smooth[positions+3,xs[:,None]]+smooth[positions+2,xs[:,None]])*.5
    contrast=below[...,0]-above[...,0]
    neutral_step=np.clip(below[...,2]-above[...,2],-14.,20.)
    score=np.clip(contrast,-40.,58.)+.35*neutral_step-.90*np.abs(offsets)
    coherent=cv2.GaussianBlur(score.astype(np.float32),(1,11),1.7)
    choice=(.25*score+.75*coherent).argmax(axis=1)
    chosen=positions[np.arange(len(columns)),choice].astype(np.float32)
    registered=cv2.GaussianBlur(chosen[:,None],(1,7),1.45)[:,0]/2.
    evidence=coherent[np.arange(len(columns)),choice]
    distance=indices-registered[None,:]
    visible[:,columns]=(distance>=1.4)&(distance<=max(4.7,8.6*scale))&(evidence[None,:]>8.)
    return visible


def patch_rails(source, shapes, original, side, rear, materials, capture, first_frame):
    """Add paint only where fine source pixels corroborate the measured body surface."""
    updated={k:v.copy() for k,v in original.items()}
    recovered=np.zeros_like(original['paint'])
    strong=np.zeros_like(recovered)
    residual=[]
    for i,(box,hi,inliers,error) in enumerate(registered_regions(source,shapes['car'],capture,first_frame)):
        height,width=original['paint'][i][box].shape
        y=cv2.cvtColor(hi,cv2.COLOR_RGB2GRAY).astype(np.float32).reshape(height,2,width,2)
        y_min=y.min(axis=(1,3))
        y_median=np.median(y,axis=(1,3))
        y_max=y.max(axis=(1,3))
        neutral=np.ptp(hi.astype(np.float32),axis=-1).reshape(height,2,width,2).mean(axis=(1,3))
        aperture=(side[i]|rear[i])[box]
        scale=np.clip(cv2.boundingRect(shapes['car'][i].astype(np.uint8))[3]/195.,.55,1.55)
        d=delta_distance(aperture)
        near=(d>max(1.,1.3*scale))&(d<=max(5.4,9.5*scale))
        shell=shapes['car'][i][box]
        roof=shapes['roof_skin'][i][box]
        panels=shapes['paint_skin'][i][box]
        spec=materials['paint_like'][i][box]
        rubber=materials['rubber_like'][i][box]
        glass_material=materials['glass_like'][i][box]
        known_body=original['paint'][i][box]|original['metal'][i][box]
        glass=original['glass'][i][box]
        light=original['light'][i][box]
        exclude=(glass|light|original['wheel'][i][box])
        real_boundary=dilate(glass|light,1)
        # Keep the black edge where any native subpixel is dark. Reject foliage
        # pixels and abrupt bright/dark windows across a mixed screen pixel.
        substrate=(y_min>54)&(y_median>73)&(neutral<40)&((y_max-y_min)<58)
        positive=(known_body|roof|(shell&panels&spec))&~rubber&~exclude
        potential=near&positive&substrate&(~glass_material|roof)
        extra=potential&~known_body&~real_boundary
        # A small metal rail continues from an already mapped painted panel.
        eligible=potential&known_body
        for region in component_masks(extra|eligible,4):
            if (region&known_body).any():
                eligible|=region
        lower=visible_lower_rail(hi,rear[i][box],scale)
        # The sustained lower step in the registered frame can resolve a
        # silver lip that the original coarse glass contour covered.
        confirmed_lower=lower & shell & ~dilate(light|original['wheel'][i][box],1)
        confirmed_lower&=(y_min>=91)&(y_median>=109)&~rubber&((y_max-y_min)<54)
        eligible|=confirmed_lower
        new_area=eligible&~known_body
        for name in ('paint','seal','hardware','glass'):
            updated[name][i][box]&=~eligible
        updated['metal'][i][box]|=eligible
        recovered[i][box]=eligible
        strong[i][box]=new_area
        residual.append([inliers,round(error,5),int(eligible.sum()),int(new_area.sum())])
    return updated,recovered,strong,residual


def reinforce_pigment(source, guide, alpha, rail, paint, luma):
    """Fit diffuse rail color from nearby calibrated paint and retain source luma."""
    direction = np.array([1., -.49, -.51], np.float32)
    direction -= direction @ luma
    red_metric = np.array([1., -.5, -.5], np.float32)
    direction /= direction @ red_metric
    for original, target, matte, zone, body in zip(source,guide,alpha,rail,paint,strict=True):
        if not zone.any():
            continue
        rgb=original.astype(np.float32)
        y=rgb @ luma
        nearby=cv2.GaussianBlur(y,(0,0),2.)
        shoulder=(target.astype(np.float32)-rgb) @ red_metric
        donor=body.astype(np.float32)*(matte>.83)
        mass=cv2.GaussianBlur(donor,(0,0),10.)
        shared=np.divide(cv2.GaussianBlur(shoulder*donor,(0,0),10.),mass,
                         out=np.full(y.shape,25.,np.float32),where=mass>.045)
        paint_strength=np.clip(1.16*shared,32.,53.)
        # An actual sharp, bright ridge retains the original, nearly neutral
        # highlight. The diffuse base also follows source intensity in shadow.
        bright=np.clip((y-166.)/72.,0.,1.)
        ridge=np.clip((y-nearby-7.)/38.,0.,1.)
        glint=np.maximum(bright*.71,bright*.29+ridge*.57)
        diffuse=paint_strength * (1.-.88*glint) * matte
        keep=np.maximum(diffuse,shoulder*(1.-.38*glint))
        new_rgb=rgb[zone]+keep[zone,None]*direction
        # Preserve the luminance of the photographed metal. Retain the source
        # variation in the red adjustment's spatial weight.
        target[zone]=np.rint(np.clip(new_rgb,0,255)).astype(np.uint8)

def sample_mean(values):
    height, width = values.shape
    return values.reshape(height//2, 2, width//2, 2).mean(axis=(1,3))


def restore_rail_chroma(original, frame, matte, mask, rail, lights, room, luma):
    """Compensate confirmed metal by a limited amount within shared color samples."""
    rgb = original.astype(np.float32)
    y = rgb @ luma
    local = cv2.GaussianBlur(y,(0,0),2.)
    dull = (y > 77.) & (y < 209.) & ~((y-local > 26.) & (y > 155.))
    metal = rail & dull & ~mask & (matte > .30) & ~dilate(lights,3)
    red = (frame.astype(np.float32)-rgb) @ np.array([1.,-.5,-.5],np.float32)
    # Estimate how much red reaches one 4:2:0 sample after boundary damping.
    # Reallocate within a sample only if at least two pixels are editable.
    available = sample_mean(metal*np.maximum(red,0.))
    predicted = sample_mean(np.where(mask,0.,red*room))
    needed = np.clip(19.-predicted,0.,10.)
    gain = np.divide(needed,available,out=np.zeros_like(available),where=available>0.)
    gain = np.minimum(gain,.65)
    held_fraction = sample_mean(mask)
    eligible = (held_fraction <= .50) & (held_fraction > 0.)
    # Preserve the measured dark rim next to the targeted part. The lower
    # budget limits chroma spreading into the very dark original pixels.
    dark_rim = mask & (y < 96.) & ((y+10. < local) | (y < 64.))
    same_sample = sample_mean(dark_rim) > 0.
    close_rim = sample_mean(dilate(dark_rim,1)) > 0.
    seal_budget = np.where(same_sample,.32,np.where(close_rim,.62,1.))
    gain *= eligible * seal_budget
    increase = gain.repeat(2,axis=0).repeat(2,axis=1)
    return np.minimum(room+increase*metal,1.)


def protect_shared_chroma(source, images, alpha, guarded, luma, rail=None, lights=None):
    """Reduce new chroma at a protected part's 4:2:0 sample boundary."""
    for i,(original,frame,matte,mask) in enumerate(zip(source,images,alpha,guarded,strict=True)):
        h,w=mask.shape
        count=mask.reshape(h//2,2,w//2,2).sum(axis=(1,3))
        room=np.repeat(np.repeat((1.-count/4.)**1.35,2,axis=0),2,axis=1)
        if rail is not None:
            room=restore_rail_chroma(original,frame,matte,mask,rail[i],lights[i],room,luma)
        transition=(room<1)&~mask&(matte>0)
        delta=frame[transition].astype(np.float32)-original[transition]
        luminance=(delta @ luma)[:,None]
        value=original[transition]+luminance+(delta-luminance)*room[transition,None]
        frame[transition]=np.rint(np.clip(value,0,255)).astype(np.uint8)


def compensate_delivery_loss(source, images, reference, alpha, rail, optical, forbidden, lights, luma):
    """Use measured export loss to restore latent-derived color in safe rail samples."""
    red = np.array([1.,-.5,-.5],np.float32)
    for original,image,delivered,matte,metal,glass,held,lamp in zip(
            source,images,reference,alpha,rail,optical,forbidden,lights,strict=True):
        rgb = original.astype(np.float32)
        y = rgb @ luma
        local = cv2.GaussianBlur(y,(0,0),2.)
        predicted = image.astype(np.float32)-rgb
        color = predicted-(predicted @ luma)[...,None]
        intended = color @ red
        observed = (delivered.astype(np.float32)-rgb) @ red
        dark_optical = glass & (y < 105.) & ((y+9. < local) | (y < 70.))
        editable_samples = sample_mean(held) == 0.
        interior = editable_samples.repeat(2,axis=0).repeat(2,axis=1)
        distinct = ~dilate(dark_optical,4) & ~dilate(lamp,5)
        diffuse = (y > 68.) & (y < 212.) & ~((y-local > 25.) & (y > 153.))
        write = metal & interior & distinct & diffuse & ~held & (matte > .33) & (intended > 14.)
        # Drain only a limited part of the measured loss. Keep the local hue
        # direction and luminance that came from the earlier decoded edit.
        missing = np.clip(.78*intended-observed,0.,24.)
        gain = np.minimum(1.2*missing/np.maximum(intended,1.),.95)
        updated = image[write].astype(np.float32)+gain[write,None]*color[write]
        image[write] = np.rint(np.clip(updated,0,255)).astype(np.uint8)

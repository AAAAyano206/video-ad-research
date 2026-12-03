"""Repair source-induced optical flashes while retaining a registered car edit.

This writes a CPU candidate from verified delivered media. It does not replace
an original file or call H3, ModelArts, or Hypit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from station_model import (COUNT, DELIVERY, FONT, GROUND_MARKS, SCALE, WORK, affine,
                           audio_bytes, digest, high, rgb_output)

# Broad support read directly from the locked mother. Exact pixels require a
# second, image-based temporal anomaly check against the clean references.
EVENTS = (
    (0, 4, (248, 298, 461, 384)),
    (14, 21, (0, 0, 497, 178)),
    (27, 33, (341, 216, 576, 384)),
    (33, 39, (0, 0, 207, 165)),
    (33, 40, (157, 170, 491, 384)),
    (39, 45, (369, 0, 576, 235)),
    (63, 70, (183, 276, 455, 384)),
    (67, 77, (0, 0, 492, 264)),
    (81, 88, (72, 185, 420, 384)),
    (99, 106, (0, 0, 235, 195)),
    (104, 112, (151, 170, 514, 384)),
    (129, 136, (0, 0, 516, 204)),
)
CLEAN = np.array([6, 10, 12, 24, 25, 47, 51, 54, 58, 60, 62, 79, 89, 93, 96, 98, 113,
                  116, 120, 125, 127, 138, 140, 143])
SAMPLE = (18, 36, 42, 72, 84, 108, 132)
IDENTITY = np.float32([[1., 0., 0.], [0., 1., 0.]])


def event_masks(width: int, height: int) -> np.ndarray:
    result = np.zeros((COUNT, height, width), dtype=np.uint8)
    for first, last, (left, top, right, bottom) in EVENTS:
        result[first:last+1, top:bottom, left:right] = 1
    return result


def feature_image(rgb):
    return cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))


def ground_points():
    horizontal = np.arange(COUNT)
    values = [np.interp(horizontal, GROUND_MARKS[:, 0], GROUND_MARKS[:, i]) for i in range(5, 9)]
    return np.stack(values, axis=1).reshape(COUNT, 2, 2).astype(np.float32)*SCALE


def tracked_fit(source, target, scope, region):
    allowed = np.uint8(region & ~scope)*255
    points = cv2.goodFeaturesToTrack(source, 260, .012, 6, mask=allowed)
    if points is None or len(points) < 10:
        return IDENTITY, 0
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(source, target, points, None, winSize=(25, 25), maxLevel=3)
    if tracked is None or status is None:
        return IDENTITY, 0
    valid = status.ravel() > 0
    coordinates = np.rint(tracked.reshape(-1, 2)).astype(np.int32)
    height, width = scope.shape
    valid &= (coordinates[:, 0] >= 0) & (coordinates[:, 0] < width)
    valid &= (coordinates[:, 1] >= 0) & (coordinates[:, 1] < height)
    idx = np.where(valid)[0]
    if len(idx) < 8:
        return IDENTITY, 0
    idx = idx[~scope[coordinates[idx, 1], coordinates[idx, 0]]]
    if len(idx) < 8:
        return IDENTITY, 0
    fit, inliers = cv2.estimateAffinePartial2D(points[idx], tracked[idx], method=cv2.RANSAC,
                                                ransacReprojThreshold=2, maxIters=1200)
    if fit is None or inliers is None or int(inliers.sum()) < 8:
        return IDENTITY, 0
    scale = np.linalg.norm(fit[0, :2])
    if not (.80 <= scale <= 1.23) or max(abs(fit[:, 2])) > 135:
        return IDENTITY, 0
    # Source motion here is predominantly horizontal. A partial-affine fit
    # over a corner of the frame can otherwise lift the whole foreground into
    # the sky as it extrapolates beyond the few surviving trees.
    valid_points = inliers.ravel() > 0
    offset = np.median((tracked[idx]-points[idx])[valid_points,0,:], axis=0)
    if abs(float(offset[1])) > 8 or abs(float(offset[0])) > 105:
        return IDENTITY, 0
    transform = IDENTITY.copy()
    transform[:, 2] = offset
    return transform, int(inliers.sum())


def mapper(features, target, anchor, event_mask, archive_matte, wheel_points):
    y, _ = np.indices((DELIVERY[1], DELIVERY[0]))
    upper, supported_upper = tracked_fit(features[anchor], features[target], event_mask, y < 154)
    lower, supported_lower = tracked_fit(features[anchor], features[target], event_mask, y >= 330)
    car = affine(wheel_points[anchor], wheel_points[target])
    source_outside = (archive_matte < .03).astype(np.float32)
    def outside(fit):
        return cv2.warpAffine(source_outside, fit, DELIVERY, flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT_101) > .999
    upper_usable, lower_usable = outside(upper), outside(lower)
    def warp(image, target_image):
        def map_to(fit):
            return cv2.warpAffine(image.astype(np.float32), fit, DELIVERY, flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT_101)
        # No background restoration may sample a vehicle pixel from the
        # clean reference. Where the old roof occludes the required point,
        # fall back to same-position background, or the unedited current frame.
        backup = np.where(source_outside[..., None] > .99, image, target_image)
        return (np.where(upper_usable[..., None], map_to(upper), backup),
                np.where(lower_usable[..., None], map_to(lower), backup), map_to(car))
    return warp, [supported_upper, supported_lower]


def smooth_lab(rgb):
    u = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(u, cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab, cv2.GaussianBlur(lab, (0, 0), 13.)


def choose_anchors(n):
    idx = int(np.searchsorted(CLEAN, n))
    lower = int(CLEAN[max(0, idx-1)])
    upper = int(CLEAN[min(len(CLEAN)-1,idx)])
    spread = ((n-lower)/(upper-lower)) if lower != upper else 0.
    return list(dict.fromkeys([lower, upper])), spread


def fuse(chosen, spread, supports, matte):
    if len(chosen) == 1:
        upper, lower, car = chosen[0]
    else:
        def combine(layer, counts):
            confidence = np.array(counts, dtype=float)
            if np.max(confidence) > 0:
                confidence = np.power(confidence, .55)
            else:
                confidence = np.ones(2)
            preference = confidence*np.array([1-spread, spread])
            amount = float(preference[1]/preference.sum())
            return (1-amount)*chosen[0][layer]+amount*chosen[1][layer]
        upper = combine(0, [support[0] for support in supports])
        lower = combine(1, [support[1] for support in supports])
        car = combine(2, [1, 1])
    const_car = cv2.GaussianBlur((matte > .4).astype(np.float32), (0, 0), 4.)[..., None]
    gravel = np.clip((np.arange(DELIVERY[1])-294)/32, 0, 1).astype(np.float32)[:, None, None]
    background = upper*(1-gravel)+lower*gravel
    return background*(1-const_car)+car*const_car


def protection_weight(source, expected, support):
    _, current = smooth_lab(source)
    _, neutral = smooth_lab(expected)
    diff = current-neutral
    color = np.linalg.norm(diff[:, :, 1:], axis=2)
    boost = np.maximum(diff[:, :, 0], 0.)
    tint = np.clip((color-10)/16, 0, 1)
    bright = np.clip((boost-18)/23, 0, 1)
    flash = np.maximum(tint*.90, np.minimum(tint*2, bright))
    flash *= support > 0
    count, components, props, _ = cv2.connectedComponentsWithStats((flash>.33).astype(np.uint8), connectivity=8)
    hits = np.flatnonzero((props[:, cv2.CC_STAT_AREA] >= 160) & (np.arange(count)>0))
    signal = np.isin(components, hits).astype(np.uint8)
    halo = cv2.dilate(signal, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(39,39))).astype(np.float32)
    core = np.maximum(flash, bright*.91)*halo
    edge_alpha = np.clip(cv2.distanceTransform(support, cv2.DIST_L2, 5)/13., 0, 1)
    w = cv2.GaussianBlur(core.astype(np.float32),(0,0),4.)*edge_alpha
    return np.where(w >= .10, np.minimum(w*1.35, .96), 0.).astype(np.float32)


def reduce(actual, expected, weight):
    lab, original_smooth = smooth_lab(actual)
    goal, goal_smooth = smooth_lab(expected)
    delta = (goal_smooth-original_smooth)*weight[..., None]
    strong = np.clip((weight-.55)/.35, 0, 1)
    high_color = goal[:, :, 1:] - lab[:, :, 1:]
    delta[:, :, 1:] = (1-strong[..., None]*.48)*delta[:, :, 1:]+strong[..., None]*.48*high_color
    clipped = (actual.max(axis=2) >= 234) | ((original_smooth[:, :, 0]-goal_smooth[:, :, 0]) > 32)
    local_detail = ((goal-goal_smooth)-(lab-original_smooth))[:, :, 0]*clipped*np.clip(strong*.82,0,1)
    delta[:, :, 0] += local_detail
    corrected = cv2.cvtColor(np.clip(np.rint(lab+delta), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    corrected[weight == 0] = actual[weight == 0]
    return corrected


def lost_road_texture(source, expected, support, vehicle):
    observed, _ = smooth_lab(source)
    reference, _ = smooth_lab(expected)
    texture_lost = np.clip((observed[:, :, 0]-reference[:, :, 0]-38)/37, 0, 1)
    neutral_pavement = np.linalg.norm(reference[:, :, 1:]-128., axis=2) < 18
    ground_rows = np.arange(DELIVERY[1])[:, None] >= 321
    eligible = (support > 0) & (vehicle < .03) & ground_rows & neutral_pavement
    screen = (observed[:, :, 0] >= 198) & (reference[:, :, 0] < 180)
    return np.clip(cv2.GaussianBlur((texture_lost*screen*eligible).astype(np.float32), (0, 0), 4.)
                   *eligible*1.7, 0, .97)


def figure(path, original, actual, repaired, scope):
    width, height = 1195, 85+len(SAMPLE)*165
    sheet = Image.new('RGB', (width,height),'#142533')
    draw = ImageDraw.Draw(sheet)
    heading = ImageFont.truetype(FONT,22)
    small = ImageFont.truetype(FONT,15)
    draw.text((18, 9), '侧视整车真实试跑 · 原片彩光恢复', font=heading, fill='white')
    draw.text((18, 39), '只在母片出现异常色斑的位置，借同一镜头清洁帧恢复。第三栏是复验前像素。',
              font=small, fill='#b7dce6')
    for row, frame in enumerate(SAMPLE):
        mask = scope[frame]
        for col, (images, title) in enumerate(((original,'原母版'), (actual,'原 H3 VAE/Hypit 实片'), (repaired,'修复候选'))):
            x=16+col*396
            y=76+row*165
            draw.text((x,y),f'{frame/24:.2f} 秒 {title}',font=small,fill='white')
            img=Image.fromarray(images[frame]).resize((365,141),Image.Resampling.LANCZOS)
            sheet.paste(img,(x,y+22))
        draw.text((1010,y),f'{100*mask.mean():.1f}% 修理区',font=small,fill='#b7dce6')
    sheet.save(path,quality=94,subsampling=0)


def run(source: Path, controls: Path, out: Path):
    cv2.setNumThreads(2)
    out.mkdir(parents=True, exist_ok=True)
    delivery = json.loads((source/'delivery/delivery.json').read_text())
    file = source/'delivery/replacement.mp4'
    master = source/'delivery/master.mp4'
    if digest(file) != delivery['variant']['file_sha256'] or digest(master) != delivery['master']['file_sha256']:
        raise ValueError('Original H3/Hypit delivery receipts no longer match the source bytes.')
    if audio_bytes(master) != audio_bytes(file):
        raise ValueError('The test video does not have the original PCM.')
    original = high.read(master)
    actual = high.read(file)
    with np.load(controls, allow_pickle=False) as fields:
        matte = fields['matte']
    if actual.shape != original.shape or matte.shape != actual.shape[:3]:
        raise ValueError('The registered clip no longer matches the 144-frame controls.')
    events = event_masks(*DELIVERY)
    features = [feature_image(frame) for frame in original]
    wheels = ground_points()
    repair = actual.copy()
    masks = np.zeros(matte.shape,dtype=bool)
    facts=[]
    for f in np.where(events.any(axis=(1,2)))[0]:
        anchors, spread = choose_anchors(f)
        source_refs = []
        candidate_refs = []
        matches = []
        for anchor in anchors:
            make, support = mapper(features,f,anchor,events[f]>0,matte[anchor],wheels)
            source_refs.append(make(original[anchor], original[f]))
            candidate_refs.append(make(actual[anchor], actual[f]))
            matches.append(support)
        expected_source = fuse(source_refs,spread,matches,matte[f])
        expected_candidate = fuse(candidate_refs,spread,matches,matte[f])
        weight = protection_weight(original[f],expected_source,events[f])
        paved = lost_road_texture(original[f],expected_source,events[f],matte[f])
        paved = np.where(paved >= .08, paved, 0.)
        accepted = (weight > 0) | (paved > 0)
        if not np.any(accepted):
            continue
        changed = reduce(actual[f],expected_candidate,weight)
        changed = np.rint(changed + paved[..., None]*(expected_candidate-changed)).clip(0,255).astype(np.uint8)
        repair[f] = changed
        masks[f] = accepted
        before = np.mean(np.abs(actual[f][accepted]-expected_candidate[accepted]))
        after = np.mean(np.abs(changed[accepted]-expected_candidate[accepted]))
        facts.append({'frame':int(f), 'reference_frames':anchors,'registered_feature_inliers':matches,
                      'affected_pixels':int(accepted.sum()), 'clipped_road_pixels_recovered':int((paved > 0).sum()),
                      'expected_neighborhood_mae_before_after':[round(float(before),3),round(float(after),3)]})
    if not facts or np.any(repair[~masks] != actual[~masks]):
        raise ValueError('There is no supported correction, or an unverified pixel changed.')
    candidate = out/'flare-repair-candidate.mp4'
    rgb_output(candidate,repair,master)
    if audio_bytes(candidate) != audio_bytes(master):
        raise ValueError('The preview changed original PCM.')
    before, after = np.array([row['expected_neighborhood_mae_before_after'] for row in facts]).mean(axis=0)
    proof = {'stage':'Registered temporal reconstruction on a genuine delivered variant, CPU candidate',
             'source_hypit_receipt_sha256':digest(source/'delivery/delivery.json'),
             'source_actual_video_sha256':digest(file), 'controls_sha256':digest(controls),
             'changed_pixels_outside_independent_mother_flare_mask':0,
             'background_warps_exclude_reference_vehicle_mask':True,
             'audio_pcm_unchanged_in_local_candidate':True,'new_modelarts_calls':0,'new_hypit_calls':0,
             'frames_total':COUNT,'frames_with_supported_flare_repair':len(facts),
             'median_affected_pixels_of_repaired_frames':int(np.median([row['affected_pixels'] for row in facts])),
             'mean_per_frame_rgb_mae_before_after_to_registered_temporal_reference':[round(float(before),3),round(float(after),3)],
             'anchor_time_screening':'Manual source-only still review, followed by robust feature and original-image chroma checks',
             'candidate_sha256':digest(candidate),'frames':facts}
    (out/'summary.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2)+'\n')
    np.savez_compressed(out/'candidate-pixels.npz', guide=repair, detected_flare=masks)
    figure(out/'flare-comparison.jpg',original,actual,repair,masks)
    print(json.dumps({k: v for k,v in proof.items() if k not in ('frames',)},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=WORK.parent/'actual')
    parser.add_argument('--controls',type=Path,default=WORK/'controls.npz')
    parser.add_argument('--out',type=Path,default=WORK.parent/'flare-recovery')
    args=parser.parse_args()
    run(args.source.resolve(),args.controls.resolve(),args.out.resolve())

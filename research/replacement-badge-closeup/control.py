"""Track a macro crest and adapt actual H3 enamel and metallic line pixels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".runtime/replacement-badge-closeup"
SOURCE = WORK / "source/reference-native.mp4"
SIZED = WORK / "hypit/mother-1usrlj87/sized-master.mp4"
MASTER_SHA = "3fd0f59d9d5a3128f427206f535b49510694e6d7a38057f577926c60ab735d2a"
TARGET_SHA = "b5f4e691462f42cfb5abfd00c8b56d7c7b4009959c43689b2aa09d1cd254b303"
MODEL = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
FRAMES, HEIGHT, WIDTH = 144, 384, 576
FONT = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")

# Enlarged reads of the outer shield, in the exact sized mother. The painted
# interior below is inset again, and never uses any point on this perimeter.
MANUAL = np.float32(((0,250,149,326,215), (12,245,149,329,218),
                     (24,241,147,331,222), (36,236,146,335,226),
                     (48,232,143,340,230), (60,225,139,343,235),
                     (72,222,135,348,241), (84,216,131,352,245),
                     (96,211,127,357,251), (108,209,123,360,257),
                     (120,204,120,364,261), (132,203,116,366,266),
                     (143,203,116,367,272)))
OUTLINE = np.float32(((.50,.00), (.71,.025), (.92,.082), (.978,.127),
                      (.996,.195), (.991,.450), (.956,.579), (.886,.694),
                      (.763,.817), (.624,.921), (.516,.989), (.474,.992),
                      (.359,.930), (.222,.827), (.110,.714), (.041,.602),
                      (.006,.471), (.005,.236), (.026,.150), (.089,.095), (.289,.031)))
DONOR_BOX = np.float32(((156,90), (231,90), (231,159), (156,159)))
DONOR_INTERIOR = np.int32(((192,94), (226,102), (226,124), (221,134), (211,144),
                           (192,154), (174,144), (164,133), (159,122), (160,101)))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_video(path):
    process = subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-an", "-threads", "1",
                                       "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], timeout=25)
    return np.frombuffer(process, np.uint8).reshape(FRAMES, HEIGHT, WIDTH, 3)


def provenance(sized):
    source_receipt = WORK / "source/master-receipt.json"
    target_receipt = WORK / "target/receipt.json"
    framing_receipt = WORK/"hypit/mother.json"
    source_picture = WORK / "source/reference.png"
    target = WORK / "target/reference.png"
    source, proof, framing = [json.loads(p.read_text()) for p in (source_receipt,target_receipt,framing_receipt)]
    if (sha(SOURCE)!=MASTER_SHA or source["video_sha256"]!=MASTER_SHA or source["output_sha256"]!=MASTER_SHA
            or source["reference_png_sha256"]!=sha(source_picture) or proof["anchor_sha256"]!=sha(source_picture)
            or proof["reference_png_sha256"]!=TARGET_SHA or sha(target)!=TARGET_SHA
            or not source["completed"] or not proof["completed"] or source["model"]!=MODEL or proof["model"]!=MODEL
            or framing["outputs"][0]["source_sha256"]!=sha(sized)
            or framing["outputs"][0]["original_input_sha256"]!=MASTER_SHA):
        raise ValueError("The macro mother, target image and Hypit sizing are not bound to their native receipts")
    return np.asarray(Image.open(target).convert("RGB")), {"source_sha256": MASTER_SHA,
            "sized_source_sha256": sha(sized), "source_capture_receipt_sha256": sha(source_receipt),
            "target_capture_receipt_sha256": sha(target_receipt), "target_png_sha256": TARGET_SHA,
            "target_anchor_sha256": proof["anchor_sha256"], "model": MODEL,
            "source_h3_prompt_id": source["prompt_id"], "target_h3_prompt_id": proof["prompt_id"],
            "hypit_sizing_receipt_sha256": sha(framing_receipt)}


def clamp_ease(value):
    u = np.clip(value, 0., 1.)
    return u*u*(3.-2.*u)


def outline(box):
    return OUTLINE*(box[2:]-box[:2]) + box[:2]


def corners(box):
    l, t, r, b = box
    return np.float32(((l,t), (r,t), (r,b), (l,b)))


def mono(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    # Local contrast normalization reduces the moving specular lobe's effect.
    return cv2.createCLAHE(2.4, (12,8)).apply(gray)


def key_features(image, box):
    band = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.polylines(band, [np.rint(outline(box)).astype(np.int32)], True, 255, thickness=15)
    return cv2.goodFeaturesToTrack(image, 45, .015, 5, mask=band, blockSize=5)


def refine(before, after, points, base, expected):
    if points is None or len(points)<10:
        return expected, 0
    origin, extent = base[:2], base[2:]-base[:2]
    target = (points-origin)*(expected[2:]-expected[:2])/extent+expected[:2]
    options = {"winSize": (21,21), "maxLevel": 2,
               "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, .02)}
    moved, found, _ = cv2.calcOpticalFlowPyrLK(before, after, points, target.copy(),
                                             flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **options)
    if moved is None:
        return expected, 0
    reverse, returned, _ = cv2.calcOpticalFlowPyrLK(after, before, moved, points.copy(),
                                                   flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **options)
    if reverse is None:
        return expected, 0
    error = np.linalg.norm((reverse-points)[:,0], axis=1)
    close = (error<.70) & (found[:,0]>0) & (returned[:,0]>0)
    close &= np.linalg.norm((moved-target)[:,0], axis=1)<5.0
    if np.count_nonzero(close)<8:
        return expected, 0
    transform, inliers = cv2.estimateAffinePartial2D(points[close,0], moved[close,0], method=cv2.RANSAC,
                                                    ransacReprojThreshold=1.2)
    if transform is None or int(inliers.sum())<8:
        return expected, 0
    moved_box = cv2.transform(corners(base)[None],transform)[0]
    candidate = np.r_[moved_box.min(axis=0),moved_box.max(axis=0)]
    delta = candidate-expected
    if np.max(np.abs(delta))>4.1 or abs(transform[1,0])>.036:
        return expected, 0
    return expected + np.clip(delta, -2.4, 2.4)*.62, int(inliers.sum())


def track(frames):
    normalized = [mono(frame) for frame in frames]
    manual_frames = [int(i) for i in MANUAL[:,0]]
    features = [key_features(normalized[i], row[1:]) for i,row in zip(manual_frames,MANUAL,strict=True)]
    anchors = np.column_stack([np.interp(np.arange(FRAMES), MANUAL[:,0], MANUAL[:,i]) for i in range(1,5)]).astype(np.float32)
    refined = anchors.copy()
    scores = np.zeros(FRAMES, np.int16)
    for i,estimate in enumerate(anchors):
        key = int(np.argmin(np.abs(MANUAL[:,0]-i)))
        home = manual_frames[key]
        if i!=home:
            refined[i],scores[i] = refine(normalized[home], normalized[i], features[key], MANUAL[key,1:], estimate)
    delta = cv2.GaussianBlur(refined-anchors, (1,7), 0., sigmaY=1.25, borderType=cv2.BORDER_REPLICATE)
    return anchors+delta, scores


def donor_fields(target):
    lab = cv2.cvtColor(target.astype(np.float32)/255., cv2.COLOR_RGB2LAB)
    mask = np.zeros(target.shape[:2], np.uint8)
    cv2.fillPoly(mask, [DONOR_INTERIOR], 1)
    safe = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    weight = clamp_ease((safe-1.)/2.2).astype(np.float32)
    luma = lab[...,0]
    localized = cv2.GaussianBlur(luma*weight, (0,0), 4.1)/np.maximum(cv2.GaussianBlur(weight, (0,0),4.1), .03)
    yy = np.arange(target.shape[0])[:,None]
    # Isolate bright real pixels of the H3-produced sloped line. The broad
    # limit suppresses chrome or mottling around the rest of the shield.
    detail = np.where((yy>=106)&(yy<=129), np.clip(luma-localized-2., 0., 31.), 0.).astype(np.float32)
    return lab[...,1:]*weight[...,None], detail*weight, weight


def compose(source, box, target_fields):
    x0,y0,x1,y1 = box
    donor_colors, donor_line, donor_alpha = target_fields
    shape = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.fillPoly(shape,[np.rint(outline(box)).astype(np.int32)],1)
    distance = cv2.distanceTransform(shape, cv2.DIST_L2, 5)
    safe_margin = max(5.8,(x1-x0)*.071)
    source_matte = clamp_ease((distance-safe_margin)/max(3.1,(x1-x0)*.044))
    transform = cv2.getPerspectiveTransform(DONOR_BOX, corners(box))
    projected_alpha = cv2.warpPerspective(donor_alpha, transform, (WIDTH, HEIGHT))
    matte = np.where(source_matte*projected_alpha>.008, source_matte*projected_alpha, 0.).astype(np.float32)
    guard_hood = shape==0
    guard_chrome = (distance>0)&(distance<=safe_margin)
    guard_seam = np.broadcast_to(np.arange(HEIGHT)[:,None]>=y1+16., (HEIGHT,WIDTH))
    clip = np.any(np.stack((guard_hood,guard_chrome,guard_seam)),axis=0)
    if np.any((matte>0)&clip):
        raise AssertionError("A graphic edit overlaps a chrome, hood or seam hold")
    line = cv2.warpPerspective(donor_line,transform,(WIDTH,HEIGHT))/np.maximum(projected_alpha,.02)
    color = cv2.warpPerspective(donor_colors,transform,(WIDTH,HEIGHT))/np.maximum(projected_alpha[...,None],.02)
    visible = np.argwhere(matte>0)
    lo = visible.min(axis=0); hi = visible.max(axis=0)+1
    l,t,r,b = int(lo[1]),int(lo[0]),int(hi[1]),int(hi[0])
    sl = np.s_[t:b,l:r]
    pixels = source[sl].astype(np.float32)/255.
    original = cv2.cvtColor(pixels,cv2.COLOR_RGB2LAB)
    desired = original.copy()
    shines = clamp_ease((original[...,0]-56.)/29.)
    high = clamp_ease(line[sl]/18.)
    influence = (.88-.66*shines)[...,None]
    desired[...,1:] = original[...,1:] + (color[sl]-original[...,1:])*influence
    desired[...,0] = np.clip(original[...,0]-3.3*(1.-shines)*(1.-high) + line[sl]*(.99-.31*shines), 0.,100.)
    transformed = cv2.cvtColor(desired,cv2.COLOR_LAB2RGB)
    result = source.copy()
    result[sl] = np.rint(np.clip(pixels+(transformed-pixels)*matte[sl][...,None], 0.,1.)*255.).astype(np.uint8)
    result[matte==0] = source[matte==0]
    guards = {"guard_chrome": guard_chrome, "guard_hood": guard_hood,
              "guard_seam": guard_seam, "guard_outside": matte==0}
    diff = np.any(result!=source,axis=-1)
    if any(np.any(diff&value) for value in guards.values()):
        raise AssertionError("Pre-codec pixel protection failed")
    return result, matte, guards, {"protected_outline_inset_px": float(safe_margin), "changed_pixels": int(diff.sum()),
                                   "core_pixels": int((matte>.6).sum()), "max_line_delta_lab_l": float(line.max())}


def evidence(path, images, edited, donor, boxes):
    canvas = Image.new("RGB", (1368, 1510), "#132938")
    draw = ImageDraw.Draw(canvas)
    large = ImageFont.truetype(FONT, 30) if FONT.is_file() else ImageFont.load_default()
    small = ImageFont.truetype(FONT, 20) if FONT.is_file() else ImageFont.load_default()
    draw.text((20,12), "原 H3 车标特写 · 盾牌内图案替换", font=large, fill="white")
    view = Image.fromarray(donor).crop((140,81,245,170)).resize((240,204), Image.Resampling.BICUBIC)
    canvas.paste(view,(20,64))
    draw.text((287,89), "左侧为实际原 H3 青色与银线参考", font=small, fill="white")
    draw.text((287,128), "进入模型前的结构引导保留母版镀铬外沿和机盖。", font=small, fill="#bfd3df")
    draw.text((287,167), "适配源反光，车标随母版推进。", font=small, fill="#bfd3df")
    for j,i in enumerate((0,36,72,96,134)):
        x0,y0,x1,y1 = boxes[i]
        margin = 15
        bound = tuple(map(int,(x0-margin,y0-margin,x1+margin,y1+margin)))
        for column,seq in enumerate((images,edited)):
            u,v = 18+column*676, 290+j*242
            label = "母版" if column==0 else "车标内图配准引导"
            draw.text((u,v), f"{i/24:.2f} 秒 · {label}", font=small, fill="white")
            frame = Image.fromarray(seq[i])
            thumb = frame.resize((302,201),Image.Resampling.BICUBIC)
            crop = frame.crop(bound)
            crop.thumbnail((270,204),Image.Resampling.BICUBIC)
            canvas.paste(thumb,(u,v+31))
            canvas.paste(crop,(u+325,v+31))
    canvas.save(path, quality=94, subsampling=0)


def run(sized, output):
    cv2.setNumThreads(2)
    target, lineage = provenance(sized)
    pictures = read_video(sized)
    poses, support = track(pictures)
    fields = donor_fields(target)
    archive = [compose(picture, box, fields) for picture,box in zip(pictures,poses,strict=True)]
    edited, matte, guards, observations = zip(*archive, strict=True)
    edited, matte = np.stack(edited), np.stack(matte)
    joined_guards = {key: np.stack([part[key] for part in guards]) for key in guards[0]}
    if matte.dtype!=np.float32 or np.any(np.sum(matte>.6,axis=(1,2))<600):
        raise RuntimeError("One or more shots lack a sufficiently large interior region")
    diff = np.any(edited!=pictures,axis=3)
    if any(np.any(diff&hold) or np.any((matte>0)&hold) for hold in joined_guards.values()):
        raise AssertionError("Protected areas must remain raw mother RGB")
    output.mkdir(exist_ok=True,parents=True)
    controls = output/"controls.npz"
    np.savez_compressed(controls,guide=edited,matte=matte,**joined_guards)
    evidence(output/"same-time-guide.jpg", pictures, edited, target, poses)
    luma = np.float32((.2126,.7152,.0722))
    masks = matte>.7
    peak_before = np.array([np.percentile(a[roi] @ luma,95) for a,roi in zip(pictures,masks,strict=True)])
    peak_after = np.array([np.percentile(a[roi] @ luma,95) for a,roi in zip(edited,masks,strict=True)])
    rows = [{"frame":i, "bounds":poses[i].round(3).tolist(),"klt_inliers":int(support[i]),**row}
            for i,row in enumerate(observations)]
    report = {**lineage, "controls_sha256":sha(controls), "guide_type":"true target H3 enamel chroma/line detail projected to source shield interior with original broad luma",
              "guard_fields":list(joined_guards), "frames":FRAMES, "manual_keyframes":MANUAL[:,0].astype(int).tolist(),
              "klt_refined_frames":int(np.count_nonzero(support>=8)), "per_frame":rows,
              "guide_core_pixel_range":[min(r["core_pixels"] for r in rows),max(r["core_pixels"] for r in rows)],
              "guard_pixels_changed_before_encoding":{name: int((diff&hold).sum()) for name,hold in joined_guards.items()},
              "guide_interior_p95_luma_temporal_correlation":float(np.corrcoef(peak_before,peak_after)[0,1]),
              "weakest_matte_edge_to_traced_outline_px":float(min(r["protected_outline_inset_px"] for r in rows)),
              "scope":"one invented badge graphic, fixed metallic outline and exact hood; no arbitrary logo test"}
    (output/"control.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=SIZED)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    run(args.source, args.out)

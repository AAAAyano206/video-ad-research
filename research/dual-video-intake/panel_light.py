"""Recolor one external shot from sparse panel/light swatches and its own camera plate."""
from __future__ import annotations

import argparse
from pathlib import Path
import runpy
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
MATERIAL = runpy.run_path(str(HERE / "material_boundary.py"))
PANELS = MATERIAL["PANELS"]
CASE, PAINT, FOREST = (MATERIAL[k] for k in ("CASE", "PAINT", "FOREST"))
BASE = MATERIAL["WORK"]
WORK = BASE.with_name("dual-intake-panel-light")
BEFORE = HERE / "media/external-front-material-latent.mp4"
FILENAME = "external-panel-light-latent.mp4"
LUMA, LINEAR, SMOOTH = (MATERIAL[k] for k in ("LUMA", "LINEAR", "SMOOTH"))
W, H, COUNT = (MATERIAL[k] for k in ("W", "H", "COUNT"))
PARTS = ("hood", "left_fender", "right_fender", "left_bumper", "right_bumper")

# Donor coordinates in the 384x256 plate: left, right, cowl, intake top, fascia bottom.
# The references are grouped by observed lighting. Their timestamps never index the source.
SWATCHES = {
    "sun": ((43, 59, 251, 101, 140, 168), (54, 52, 260, 102, 140, 171),
            (72, 46, 257, 100, 141, 171)),
    "transition": ((31, 95, 260, 98, 136, 165), (122, 43, 244, 102, 144, 175),
                   (128, 43, 244, 101, 145, 176)),
    "shade": ((14, 105, 270, 99, 128, 162), (22, 101, 270, 99, 132, 166),
              (133, 43, 244, 102, 145, 176)),
}
# Small interior swatches avoid the fake lamp/glass and the donor's different intake.
SWATCH_REGIONS = (
    (.26, .72, .16, .80), (.072, .24, .12, .36), (.77, .92, .14, .39),
    (.024, .114, 1.05, 1.59), (.884, .976, 1.01, 1.56),
)
CROPS = (42, 72, 106, 113, 119, 130, 143)


def panel_weights(u, v):
    left = 1. - SMOOTH(u, .16, .29)
    right = SMOOTH(u, .71, .84)
    bumper = SMOOTH(v, .88, 1.18)
    return np.stack((1.-left-right, left*(1.-bumper), right*(1.-bumper),
                     left*bumper, right*bumper))


def donor_calibration():
    path = BASE / "h3-material-reference/hero.mp4"
    receipt = PAINT.load(path.with_name("receipt.json"))
    FOREST.demand_hash(path, receipt["video_sha256"])
    clip = PANELS["read"](path, width=384, height=256)
    grids, statistics, pictures = [], {}, []
    for state, anchors in SWATCHES.items():
        samples = []
        for frame, left, right, top, front, skirt in anchors:
            rgb = clip[frame].astype(np.float32) / 255.
            picture = Image.fromarray(clip[frame])
            marks = ImageDraw.Draw(picture)
            per_panel = []
            for u0, u1, v0, v1 in SWATCH_REGIONS:
                coords = (round(left + (right-left)*u0),
                          round(np.interp(v0, [0, 1, 2], [top, front, skirt])),
                          round(left + (right-left)*u1),
                          round(np.interp(v1, [0, 1, 2], [top, front, skirt])))
                x0, y0, x1, y1 = coords
                marks.rectangle(coords, outline="#63e1b0")
                values = rgb[y0:y1, x0:x1].reshape(-1, 3)
                red = values[:, 0] - .5*(values[:, 1]+values[:, 2])
                brightness = values @ LUMA
                # Drop the brightest glints and the near-black aperture from the base-pigment estimate.
                usable = (brightness > .021) & (brightness < np.quantile(brightness, .86))
                if not np.any(usable):
                    raise ValueError(f"No usable {state} swatch in reference frame {frame}")
                level = np.percentile(np.maximum(red[usable], 0.), (35, 70))/max(np.median(brightness[usable]), .065)
                red_material = values[usable & (red > .025)]
                blue_share = np.median(red_material[:, 2]-red_material[:, 1]) if len(red_material) else 0.
                per_panel.append([*level, blue_share])
            samples.append(per_panel)
            pictures.append((state, frame, picture))
        sample = np.median(samples, axis=0).astype(np.float32)
        grids.append(sample)
        statistics[state] = dict(zip(PARTS, sample.round(4).tolist(), strict=True))
    sheet = Image.new("RGB", (3*290, 3*145), "#102531")
    draw = ImageDraw.Draw(sheet)
    for i, (state, frame, picture) in enumerate(pictures):
        x, y = 290*(i % 3), 145*(i // 3)
        sheet.paste(picture.crop((38, 57, 328, 180)), (x, y+19))
        draw.text((x+6,y+4), f"{state} | H3 frame {frame}", fill="white")
    sheet.save(WORK/"reference-swatches.jpg", quality=94)
    return np.stack(grids), {
        "reused_reference": receipt,
        "new_h3_generation_calls": 0,
        "reference_frames_by_lighting": {state: [row[0] for row in rows] for state, rows in SWATCHES.items()},
        "relative_red_low_high_and_blue_share": statistics,
        "alignment": "by painted component and lighting; no time correspondence or donor pixels",
    }


def scope_for_plate(source, prior):
    _, lamps, cowl, track = MATERIAL["refined_scope"](source, prior)
    alphas, intakes, panels, uv = [], [], [], []
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    for i, row in enumerate(track):
        left, right, top, front, lower, skirt = row[:6]
        u = (xx*.5-left)/(right-left)
        v = np.where(yy*.5<front, (yy*.5-top)/(front-top), 1.+(yy*.5-front)/(lower-front))
        exterior = PANELS["EXTERIOR"].copy()
        # Restore the narrow shoulder outside the previous generic lamp openings.
        outer = (exterior[:, 1] >= -.12) & (exterior[:, 1] < 1.8)
        exterior[outer, 0] += np.sign(.5-exterior[outer, 0]) * -.009
        exterior[[2, 3, 4, 10, 11, 12], 1] -= .030
        intake = PANELS["INTAKE"].copy()
        intake[[0, 9, 10, 11, 17, 18, 19], 0] += np.sign(.5-intake[[0, 9, 10, 11, 17, 18, 19], 0]) * .009

        def projected(vertices):
            points = vertices.copy()
            points[:, 0] = left+points[:, 0]*(right-left)
            points[:, 1] = np.interp(points[:, 1], [-.5, 0., 1., 2., 2.2],
                                      [top-.5*(front-top), top, front, lower, skirt-1.])
            return PANELS["polygon"]((H,W), points)>0

        shell, grille = projected(exterior), projected(intake)
        guard = cowl[i] | lamps[i] | prior["badges"][i] | grille
        exposed = shell & ~guard
        # Work from one subpixel edge, including the former lamp holes and outer shoulders.
        distance = cv2.distanceTransform(exposed.astype(np.uint8), cv2.DIST_L2, 5)
        alpha = SMOOTH(distance, .75, 3.15)
        weights = panel_weights(u,v)
        label = weights.argmax(axis=0)
        panels.append(np.stack([(label == j) & (alpha >= .86) for j in range(len(PARTS))]))
        intakes.append(grille)
        alphas.append(alpha)
        uv.append((u,v))
    return (np.asarray(alphas, np.float32), lamps, cowl, prior["badges"], np.asarray(intakes),
            np.asarray(panels), track, uv)


def plate_lighting(source, panels, sun_frames=slice(28,92), shade_frames=slice(132,144)):
    brightness = np.asarray([
        [np.quantile((LINEAR[frame] @ LUMA)[panel], .58) for panel in masks]
        for frame, masks in zip(source, panels, strict=True)
    ], dtype=np.float32)
    sun = np.median(brightness[sun_frames], axis=0)
    shade = np.median(brightness[shade_frames], axis=0)
    level = (brightness-shade)/(np.maximum(sun-shade, .006))
    # The real shot controls each panel independently, including a brief return of light.
    return SMOOTH(cv2.GaussianBlur(level, (1,5), .8), -.02, .97)


def generate_guide(source, scope, calibration):
    alpha, lamps, _, _, _, panels, _, uv = scope
    weights = (panel_weights(u,v).transpose(1,2,0) for u,v in uv)
    return guide_from_panels(source,alpha,lamps,panels,weights,(v for _,v in uv),calibration)


def guide_from_panels(source,alpha,lamps,panels,weights,vertical,calibration,*,
                      sun_frames=slice(28,92),shade_frames=slice(132,144),fascia=(3,4),
                      narrow_metal=None,lamp_halo=(2.,14.,.30)):
    light = plate_lighting(source, panels,sun_frames,shade_frames)
    guide = np.empty_like(source)
    inputs = zip(source,alpha,lamps,weights,vertical,light,strict=True)
    for i, (frame,matte,lamp,regions,v,panel_light) in enumerate(inputs):
        original = LINEAR[frame]
        y = original @ LUMA
        shaded = (1.-SMOOTH(panel_light, .03, .53))[:,None]
        sunny = SMOOTH(panel_light, .42, .97)[:,None]
        style = shaded*calibration[2] + (1.-shaded-sunny)*calibration[1] + sunny*calibration[0]
        base_red = regions @ style[:,0]
        bright_red = regions @ style[:,1]
        blue = regions @ style[:,2]
        weight = cv2.GaussianBlur(matte,(0,0), 5.5)
        diffuse_y = np.divide(cv2.GaussianBlur(y*matte,(0,0),5.5), weight,
                              out=y.copy(), where=weight>.045)
        ridge = SMOOTH((y-diffuse_y)/(.009+.30*diffuse_y), .11, .99)
        sky = SMOOTH((original[...,2]-original[...,0])/(y+.013), .07, .45)
        local_light = regions @ panel_light
        # Keep the real sharp glints and sky tint, with a smaller response in diffuse paint.
        upper = (1.-SMOOTH(v,.10,.70)) * SMOOTH(y,.010,.065)
        lamp_dist = cv2.distanceTransform((~lamp).astype(np.uint8),cv2.DIST_L2,5)
        inner,outer,strength = lamp_halo
        halo = (1.-SMOOTH(lamp_dist,inner,outer)) * SMOOTH(y,.029,.18)
        clear = np.clip(.18 + .20*SMOOTH(y,.032,.18) + .53*ridge
                        + .18*sky + .19*upper + strength*halo, .15, .94)
        if narrow_metal is not None:
            # The small metal rail keeps its colored base. Preserve the strongest
            # source glints rather than letting broad gray reflections hide the base.
            keep_glint=np.maximum(ridge,SMOOTH(y,.14,.31))
            clear=np.maximum(.13,clear-.24*narrow_metal[i]*(1.-.87*keep_glint))
        reference_strength = np.clip(.35 + .77*base_red + .29*bright_red, .35, 1.20)
        side_fascia = regions[...,fascia].sum(axis=-1)
        ambient = .0025+.0045*side_fascia
        diffuse = np.power(np.maximum(y-.001,0.), .96) * (.87+.13*local_light) + ambient
        pigment = np.stack((1.20 + .89*reference_strength,
                            .26 - .137*reference_strength,
                            np.clip(.27 - .135*reference_strength + .73*blue,.10,.30)), axis=-1)
        rendered = (clear[...,None]*original + (1.-clear[...,None])*diffuse[...,None]*pigment)
        target = 255.*MATERIAL["srgb"](rendered)
        guide[i] = np.rint(np.clip(frame + matte[...,None]*(target-frame),0,255)).astype(np.uint8)
    return guide, light


def board(path, source, before, after, track, indices=CROPS):
    width, height = 338, 180
    canvas = Image.new("RGB", (width*3, (height+22)*len(indices)), "#102531")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=14)
    for row, index in enumerate(indices):
        left, right, top, _, _, skirt = track[index,:6]*2
        crop = (round(left-9),round(top-42),round(right+9),round(skirt+3))
        for column, (label, clip) in enumerate(zip(("Original","Before","After"),(source,before,after),strict=True)):
            x,y = column*width,row*(height+22)
            tile = Image.fromarray(clip[index]).crop(crop)
            tile.thumbnail((width-6,height), Image.Resampling.LANCZOS)
            if tile.width<300:
                ratio = min((width-6)/tile.width, height/tile.height)
                tile = tile.resize((round(tile.width*ratio),round(tile.height*ratio)),Image.Resampling.LANCZOS)
            canvas.paste(tile,(x+(width-tile.width)//2,y+22))
            draw.text((x+6,y+3),f"{label} | {index/24:.3f} s",fill="white",font=font)
    canvas.save(path,quality=95)


def prepare():
    source, prior = MATERIAL["load_plate"]()
    scope = scope_for_plate(source, prior)
    alpha, lamps, cowl, badges, intakes, parts, track, _ = scope
    calibration, record = donor_calibration()
    guide, light = generate_guide(source, scope, calibration)
    np.savez_compressed(WORK/"scope.npz", alpha=alpha.astype(np.float16), lamps=lamps,
                        cowl=cowl,badges=badges,intakes=intakes,parts=parts,track=track)
    PAINT.save(WORK/"reference.json", record | {"source_lighting_by_panel": light.round(5).tolist()})
    shutil.copy2(BASE/"source.mp4", WORK/"source.mp4")
    for key in ("neutral-encode", "neutral-decode"):
        shutil.copytree(BASE/key, WORK/key, dirs_exist_ok=True)
    small = np.stack([cv2.resize(frame,(384,256),interpolation=cv2.INTER_AREA) for frame in guide])
    FOREST.cropped_input(WORK/"guide.mp4", small)
    # Lossless high-resolution guide for isolating the actual decoder contribution in the export.
    np.save(WORK/"guide.npy",guide,allow_pickle=False)
    board(WORK/"guide-preview.jpg",source,PANELS["read"](BEFORE),guide,track)
    print(f"{WORK.name}: sparse reference and {len(guide)} guide frames ready",flush=True)


def finish():
    source = PANELS["read"](WORK/"source.mp4")
    before = PANELS["read"](BEFORE)
    guide = np.load(WORK/"guide.npy",mmap_mode="r",allow_pickle=False)
    with np.load(WORK/"scope.npz",allow_pickle=False) as archive:
        alpha = archive["alpha"].astype(np.float32)
        lamps,cowl,badges,intakes,parts,track = (archive[k] for k in ("lamps","cowl","badges","intakes","parts","track"))
    decoded = FOREST.from_cpu(WORK/"edited-decode/hero.mp4").astype(np.float32)
    neutral = FOREST.from_cpu(WORK/"neutral-decode/hero.mp4").astype(np.float32)
    result, no_latent, gain = PANELS["compose"](source,guide,alpha,decoded-neutral)
    guards = {"cowl":cowl,"lenses":lamps,"emblem":badges,"intakes":intakes}
    for mark in (*guards.values(),alpha==0):
        if not np.array_equal(result[mark],source[mark]):
            raise ValueError("Optical or out-of-paint pixels changed before export")
    path, delivery = PANELS["deliver"](result,WORK,FILENAME,BEFORE)
    after = PANELS["read"](path)
    readback = PANELS["audit"](source,before,after,no_latent,alpha,lamps,badges,intakes,parts)
    with np.load(BASE/"scope.npz",allow_pickle=False) as previous:
        fixed = PANELS["audit"](source,before,after,no_latent,alpha,lamps,badges,intakes,previous["parts"])
        previous_core_area = float(np.median(np.count_nonzero(previous["alpha"] >= .85,axis=(1,2))))
    optical = MATERIAL["boundary_readback"](source,before,after,guards)
    red = np.array([1.,-.5,-.5],np.float32)
    coverage = {}
    for j, name in enumerate(PARTS):
        per_frame = []
        for old, new, raw, mask in zip(before,after,source,parts[:,j],strict=True):
            area = mask & ((raw @ LUMA) >= 8.) & ((raw @ LUMA) <= 136.)
            baseline = (old[area].astype(np.float32)-raw[area]) @ red
            edited = (new[area].astype(np.float32)-raw[area]) @ red
            if len(edited):
                per_frame.append((np.mean(baseline>=8.),np.mean(edited>=8.)))
        coverage[name] = dict(zip(("before_p10","after_p10"),np.percentile(per_frame,10,axis=0).round(4).tolist()))
    board(WORK/"external-panel-light-detail.jpg",source,before,after,track)
    for group, indices in enumerate((tuple(range(0,72,4)),tuple(range(72,144,4))+(143,),
                                     tuple(range(102,124,2)))):
        board(WORK/f"chronological-{group}.jpg",source,before,after,track,indices)
    record = {
        "readback":readback,"fixed_previous_regions":fixed["panels"],"coverage_non_glints":coverage,
        "median_core_paint_area_pixels": {
            "before":previous_core_area,
            "after":float(np.median(np.count_nonzero(alpha >= .85,axis=(1,2)))),
        },
        "optical_readback":optical,"reference":PAINT.load(WORK/"reference.json"),
        "native_composition_gain":gain,"rank3":PAINT.load(WORK/"rank3.json"),
        "vae_jobs":{key:PAINT.load(WORK/key/"receipt.json") for key in ("guide-encode","edited-decode")},
        "before_sha256":FOREST.digest(BEFORE),"hypit": delivery,"visual_review":"pending",
    }
    PAINT.save(WORK/"panel-light-results.json",record)
    print(coverage,optical,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare","native","finish"))
    args = parser.parse_args()
    if args.step=="prepare":
        prepare()
    elif args.step=="native":
        PANELS["native"](WORK)
    else:
        finish()

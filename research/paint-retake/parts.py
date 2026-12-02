"""Track material scopes for the six-second coastal master and publish evidence."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parent
EXPECTED_SOURCE = "8998bea8e1ef2fe29d63e5e7456c92a03e83f2d85520350dd56591026b980d7e"
FRESH = Path(".runtime/fresh100")
STRUCTURE = Path("research/fresh100/structure-evidence/master-structure.json")
CATEGORIES = ("fender", "door", "shoulder", "glass", "wheels", "lamps", "trim", "guard", "paint", "car")
COLORS = {"fender": (240, 147, 84), "door": (74, 204, 169), "shoulder": (255, 221, 96),
          "glass": (102, 151, 237), "wheels": (195, 148, 236), "lamps": (245, 128, 158)}
# Each anchor is manually read on the master, normalized to that frame's
# tracked vehicle box. Ellipses are (cx,cy,rx,ry,x-skew per unit of relative y).
# Contours are glass (including window border), followed by near/far wheels,
# near/far lamp housings, mirror, and three points of the side shoulder line.
ANCHORS = {
    0: (
        ((.176,.280),(.179,.139),(.235,.021),(.428,.009),(.623,.018),(.760,.272),(.773,.322),(.257,.319)),
        (.246,.743,.062,.265,.053), (.029,.632,.035,.211,.005),
        (.416,.495,.086,.117,.105), (.949,.489,.048,.127,.110), (.140,.273,.069,.081,.042),
        ((.067,.298),(.218,.383),(.454,.445)),
    ),
    16: (
        ((.153,.267),(.162,.137),(.216,.038),(.383,.008),(.598,.019),(.765,.281),(.785,.341),(.224,.331)),
        (.292,.724,.077,.270,.059), (.023,.627,.036,.230,.007),
        (.468,.486,.090,.122,.106), (.954,.480,.049,.125,.102), (.167,.278,.076,.089,.062),
        ((.054,.291),(.248,.379),(.504,.431)),
    ),
    32: (
        ((.132,.250),(.156,.119),(.230,.020),(.403,.008),(.582,.031),(.738,.282),(.765,.331),(.246,.326)),
        (.346,.731,.085,.266,.059), (.027,.630,.045,.236,.007),
        (.525,.492,.092,.112,.111), (.949,.461,.044,.125,.099), (.195,.276,.070,.091,.061),
        ((.048,.298),(.286,.381),(.549,.429)),
    ),
    48: (
        ((.135,.254),(.163,.105),(.211,.026),(.413,.009),(.570,.031),(.707,.267),(.740,.320),(.234,.326)),
        (.395,.725,.101,.265,.064), (.028,.623,.058,.253,.011),
        (.571,.498,.095,.112,.114), (.955,.455,.042,.109,.095), (.222,.275,.075,.096,.066),
        ((.048,.300),(.328,.396),(.583,.428)),
    ),
    64: (
        ((.125,.254),(.168,.108),(.229,.035),(.413,.006),(.564,.026),(.700,.258),(.725,.314),(.238,.328)),
        (.461,.718,.108,.270,.070), (.052,.601,.066,.255,.015),
        (.641,.480,.092,.114,.116), (.941,.436,.045,.099,.076), (.269,.278,.074,.090,.066),
        ((.057,.294),(.344,.394),(.607,.411)),
    ),
    80: (
        ((.151,.232),(.181,.091),(.245,.030),(.410,.001),(.559,.033),(.691,.251),(.717,.298),(.224,.307)),
        (.518,.715,.112,.272,.077), (.060,.601,.070,.257,.019),
        (.698,.491,.098,.112,.117), (.944,.434,.041,.095,.078), (.323,.245,.069,.085,.069),
        ((.075,.289),(.393,.389),(.632,.396)),
    ),
    96: (
        ((.154,.242),(.185,.089),(.251,.036),(.409,.002),(.552,.032),(.674,.250),(.715,.308),(.228,.305)),
        (.524,.708,.111,.270,.066), (.057,.608,.067,.254,.021),
        (.690,.475,.098,.114,.103), (.951,.437,.044,.104,.080), (.322,.249,.063,.086,.058),
        ((.073,.290),(.390,.391),(.634,.406)),
    ),
    112: (
        ((.158,.239),(.183,.090),(.244,.036),(.409,.002),(.555,.036),(.690,.251),(.718,.305),(.225,.309)),
        (.534,.714,.111,.269,.064), (.064,.605,.070,.251,.019),
        (.715,.486,.098,.111,.107), (.958,.446,.042,.097,.076), (.337,.251,.071,.089,.066),
        ((.078,.289),(.398,.392),(.647,.400)),
    ),
    128: (
        ((.153,.248),(.177,.092),(.240,.037),(.401,.002),(.559,.039),(.680,.278),(.708,.332),(.230,.323)),
        (.540,.727,.109,.262,.066), (.067,.614,.071,.259,.015),
        (.726,.499,.097,.112,.104), (.958,.469,.042,.098,.073), (.339,.271,.069,.093,.061),
        ((.078,.315),(.395,.412),(.656,.425)),
    ),
    143: (
        ((.155,.250),(.185,.090),(.246,.041),(.398,.003),(.561,.045),(.682,.283),(.709,.333),(.245,.327)),
        (.534,.733,.112,.250,.064), (.063,.615,.068,.257,.016),
        (.714,.506,.096,.117,.101), (.956,.467,.042,.100,.074), (.339,.265,.069,.089,.060),
        ((.071,.316),(.387,.414),(.651,.439)),
    ),
}


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def component(landmarks, group, frame):
    seq = list(landmarks)
    left = max(f for f in seq if f <= frame)
    right = min(f for f in seq if f >= frame)
    earlier, later = np.asarray(landmarks[left][group]), np.asarray(landmarks[right][group])
    mix = (frame - left) / max(1, right - left)
    return earlier*(1-mix) + later*mix


def expand(mask, px):
    initial = Image.fromarray(np.asarray(mask, dtype=np.uint8)*255)
    return np.asarray(initial.filter(ImageFilter.MaxFilter(px*2+1))) > 0


def shrink(mask):
    initial = Image.fromarray(np.asarray(mask, dtype=np.uint8)*255)
    return np.asarray(initial.filter(ImageFilter.MinFilter(3))) > 0


def softened(mask, support):
    initial = Image.fromarray(np.asarray(mask, dtype=np.uint8)*255)
    return np.asarray(initial.filter(ImageFilter.GaussianBlur(1.25)))*support


def local_grid(shape, bbox):
    x0, y0, x1, y1 = bbox
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return (xx-x0)/(x1-x0), (yy-y0)/(y1-y0)


def raster_poly(coords, shape, bbox):
    x0, y0, x1, y1 = bbox
    mapped = np.array(coords) * (x1-x0, y1-y0) + (x0,y0)
    output = Image.new("L", shape[::-1])
    ImageDraw.Draw(output).polygon([tuple(c) for c in mapped], fill=255)
    return np.asarray(output) > 0


def raster_ellipse(model, grid):
    x, y = grid
    cx, cy, width, height, lean = model
    return ((x - cx - lean*(y-cy))/width)**2 + ((y-cy)/height)**2 <= 1


def export_arrays(silhouette, frame, bbox, index):
    shape = silhouette.shape
    x, y = grid = local_grid(shape, bbox)
    cabin = raster_poly(component(ANCHORS, 0, index), shape, bbox)
    front, rear, wide_light, far_light, near_mirror = [component(ANCHORS, part, index) for part in range(1,6)]
    wheels = raster_ellipse(front, grid) | raster_ellipse(rear, grid)
    lamps = raster_ellipse(wide_light, grid) | raster_ellipse(far_light, grid)
    glass = expand(cabin | raster_ellipse(near_mirror, grid), 1)
    luminance = (frame.astype(np.float32) @ np.array((.2126,.7152,.0722)))/255
    # Protect fascia openings and the most clipped specular areas independently.
    trim = ((x > front[0]+.07) & (y > .63) & (luminance < .28)) | ((y > .77) & (luminance < .19))
    trim |= (luminance > .94) | ((x > .55) & (y > .50) & (y < .72) & (luminance < .15))
    guard = (expand(glass | wheels | lamps, 1) | trim) & silhouette
    bright = (luminance >= .20) | ((x > .10) & (x < .59) & (y < .66) & (luminance >= .16))
    allowed = shrink(silhouette) & ~guard & bright

    band = component(ANCHORS, 6, index)
    center = np.interp(x.ravel(), band[:,0], band[:,1]).reshape(x.shape)
    shoulder_geo = (x >= band[0,0]) & (x <= band[-1,0]) & ((y-center) >= -.027) & ((y-center) < .105)
    left, right = max(.047,rear[0]+rear[2]*.65), front[0]-.047
    door_geo = raster_poly(((left,.36),(right,.407),(right+.01,.54),(right-.019,.74),
                            (left+.032,.682),(left-.008,.54)), shape, bbox)
    fender_geo = raster_poly(((front[0]-.115,.36),(front[0]+.157,.332),
                              (min(.98,wide_light[0]+.085),.455),
                              (min(.98,wide_light[0]+.083),.645),(front[0]+.098,.762),
                              (front[0]-.043,.740),(front[0]-.126,.514)), shape, bbox)
    fender = soften_scope(fender_geo & ~shoulder_geo, allowed)
    door = soften_scope(door_geo & ~fender_geo & ~shoulder_geo, allowed)
    shoulder = soften_scope(shoulder_geo, allowed)
    paint = soften_scope(allowed, allowed)
    return dict(fender=fender, door=door, shoulder=shoulder, glass=glass&silhouette, wheels=wheels&silhouette,
                lamps=lamps&silhouette, trim=trim&silhouette, guard=guard, paint=paint, car=silhouette)


def soften_scope(region, allowed):
    # Keep the support bound to the labeled part, instead of bleeding grilles
    # or glass into the editable zone as a side effect of feathering.
    return softened(region & allowed, region & allowed).astype(np.uint8)


def show_parts(archive, images, output, boxes=None):
    close = boxes is not None
    picks = (32, 80, 136) if close else (0, 32, 64, 96, 120, 143)
    width, height, margin, gap = 298, 143 if close else 198, 18, 12
    canvas = Image.new("RGB", (margin*2+3*width+2*gap, 99+len(picks)*(height+gap)), "#edf3f2")
    draw = ImageDraw.Draw(canvas)
    face = "/System/Library/Fonts/STHeiti Medium.ttc"
    def font(size):
        return ImageFont.truetype(face, size, index=1) if Path(face).is_file() else ImageFont.load_default(size)
    draw.text((margin, 13), "新母版车身部件｜复核补色范围和保护区", font=font(30), fill="#0f3840")
    for i, title in enumerate(("原 H3 同帧", "补色：翼子板、车门、肩线", "保护：玻璃、轮胎、前灯")):
        draw.text((margin+i*(width+gap), 66), title, font=font(20), fill="#16645f")
    for j, index in enumerate(picks):
        y = 98+j*(height+gap)
        arrays = []
        original = images[index]
        arrays.append(original)
        for names in (("fender","door","shoulder"), ("glass","wheels","lamps")):
            source = original.copy().astype(np.float32)
            for name in names:
                mat = archive[name][index] / 255
                opacity = np.clip(mat * .62, 0,.62)[...,None]
                source = source * (1-opacity) + np.array(COLORS[name]) * opacity
            arrays.append(np.rint(source).astype(np.uint8))
        for i, array in enumerate(arrays):
            x = margin+i*(width+gap)
            tile = Image.fromarray(array)
            if close:
                left, top, right, bottom = boxes[index]
                tile = tile.crop((max(0,left-8), max(0,top-6), min(tile.width,right+8), min(tile.height,bottom+6)))
                tile.thumbnail((width,height), Image.Resampling.LANCZOS)
                canvas.paste(tile, (x+(width-tile.width)//2, y+(height-tile.height)//2))
            else:
                canvas.paste(tile.resize((width,height)), (x,y))
            if not i:
                draw.rounded_rectangle((x+4,y+4,x+68,y+27), 3, fill="#174a53")
                draw.text((x+10,y+6), f"F{index:03}", font=font(15), fill="#ffffff")
    canvas.save(output / ("parts-detail.jpg" if close else "parts-track.jpg"), quality=92, subsampling=0)


def collect(source, original, out, evidence):
    sha = file_hash(source)
    if sha != EXPECTED_SOURCE:
        raise ValueError("The stored manual landmarks only correspond to the original fresh100 master")
    clips = original / "frames"
    files = sorted(clips.glob("*.png"))
    if len(files) != 144:
        raise ValueError(f"Need exact 144 frames, found {len(files)}")
    images = np.stack([np.asarray(Image.open(frame).convert("RGB")) for frame in files])
    with np.load(original / "structure-masks.npz") as baseline:
        legacy = {key: baseline[key] for key in ("car","paint","guard")}
    contours = json.loads(STRUCTURE.read_text())
    if contours["h3_master_sha256"] != sha:
        raise ValueError("Stored structure source differs from master")
    boxes = [record["track_box"] for record in contours["frame_observations"]]
    archive = {key: np.zeros(images.shape[:-1], np.uint8) for key in CATEGORIES}
    for index, (image, car, bbox) in enumerate(zip(images, legacy["car"], boxes, strict=True)):
        frame = export_arrays(car > 0, image, bbox, index)
        for label, array in frame.items():
            archive[label][index] = array * 255 if array.dtype == bool else array
    archive["residual"] = np.maximum.reduce([archive[key] for key in ("fender","door","shoulder")])
    guard = archive["guard"] > 0
    assert not np.any((archive["residual"] > 0) & guard)
    assert not np.any((archive["paint"] > 0) & guard)
    assert all(np.count_nonzero(archive[key]) for key in ("fender","door","shoulder","glass","wheels","lamps"))
    out.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    final_path = out / "parts-masks.npz"
    np.savez_compressed(final_path, **archive)
    supported = archive["residual"] > 0
    summaries = {}
    for key, values in archive.items():
        counts = (values > 0).sum(axis=(1,2))
        summaries[key] = {"frames_nonempty": int((counts > 0).sum()), "median_pixels": int(np.median(counts)),
                          "min_pixels": int(counts.min()), "max_pixels": int(counts.max())}
    receipt = {"source_sha256": sha, "mask_sha256": file_hash(final_path), "frames": 144,
               "shape": list(images.shape[:-1]), "anchor_frames": list(ANCHORS),
               "mask_range": [0,255], "summary": summaries,
               "repair_pixels_outside_legacy_scope_median": int(np.median((supported & (legacy["paint"]==0)).sum(axis=(1,2)))),
               "part_pixel_overlap_with_guard": int(np.count_nonzero(supported & guard)),
               "paint_pixel_overlap_with_guard": int(np.count_nonzero((archive["paint"] > 0) & guard)),
               "per_frame_pixel_support": {key: (archive[key]>0).sum(axis=(1,2)).tolist()
                                           for key in ("fender","door","shoulder","guard")},
               "scope": "Silhouette from real H3 frames via foreground segmentation; manual tracked image geometry for material regions"}
    (evidence / "parts-metrics.json").write_text(json.dumps(receipt, indent=2) + "\n")
    show_parts(archive, images, evidence)
    show_parts(archive, images, evidence, boxes)
    print(str(final_path))
    print(json.dumps({k:v for k,v in receipt.items() if k != "per_frame_pixel_support"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, default=FRESH / "sources/master.mp4")
    parser.add_argument("--original", type=Path, default=FRESH / "structure")
    parser.add_argument("--out", type=Path, default=FRESH / "paint-retake")
    parser.add_argument("--evidence", type=Path, default=ROOT / "parts-evidence")
    args = parser.parse_args()
    collect(args.master, args.original, args.out, args.evidence)


if __name__ == "__main__":
    main()

"""Recover narrow original paint strips beside observed lamp and wheel cores."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

from parts import ANCHORS, FRESH, ROOT, STRUCTURE, component, expand, file_hash, local_grid, raster_ellipse, raster_poly

# The tight bounds were traced on the original master at 2x near-lamp and
# near-wheel inspection scale. The far lamp and far wheel remain untouched.
CORE_ANCHORS = {
    0: ((.325,.389,.488,.592),(.239,.756,.052,.247,.055)),
    16: ((.385,.374,.540,.609),(.285,.735,.062,.252,.069)),
    32: ((.449,.372,.597,.604),(.331,.744,.065,.249,.065)),
    48: ((.493,.372,.646,.608),(.390,.740,.073,.251,.059)),
    64: ((.568,.375,.727,.613),(.456,.741,.083,.241,.072)),
    80: ((.622,.390,.772,.611),(.510,.744,.083,.246,.058)),
    96: ((.633,.390,.796,.592),(.532,.738,.087,.245,.067)),
    112: ((.649,.389,.799,.591),(.537,.745,.086,.241,.059)),
    128: ((.664,.401,.815,.594),(.535,.751,.087,.245,.065)),
    143: ((.649,.413,.799,.610),(.541,.748,.084,.244,.065)),
}


def lamp_polygon(bounds):
    x0, y0, x1, y1 = bounds
    # The observed lens is diagonal. This fitted outline includes the
    # lens and interior chrome, while excluding surrounding painted metal.
    vertices = np.array(((.02,.18),(.17,.01),(.34,.06),(.56,.24),(.84,.58),
                         (1,.83),(.91,.99),(.69,.97),(.44,.79),(.15,.53)))
    return vertices * (x1-x0, y1-y0) + (x0,y0)


def isolated_support(image, b, i, old):
    grid = local_grid(image.shape[:2], b)
    x, y = grid
    lens = expand(raster_poly(lamp_polygon(component(CORE_ANCHORS,0,i)), image.shape[:2], b), 1)
    wheel_dims = component(CORE_ANCHORS,1,i)
    wheel = expand(raster_ellipse(wheel_dims, grid), 1)
    lens_outer = expand(raster_ellipse(component(ANCHORS,3,i), grid), 3)
    wheel_outer = expand(raster_ellipse(component(ANCHORS,1,i), grid), 3)
    nontarget = expand(raster_ellipse(component(ANCHORS,2,i), grid) |
                       raster_ellipse(component(ANCHORS,4,i), grid), 2)
    preserve = lens | wheel | nontarget | (old["glass"] > 0) | (old["trim"] > 0)
    level = (image.astype(np.float32) @ np.array((.2126,.7152,.0722)))/255
    car = old["car"] > 0
    reclaimed = (old["guard"] > 0) & car & ~preserve & (level >= .31) & (level < .93)
    lamp_edge = reclaimed & lens_outer
    # Restrict wheel release to the upper arch. Side and bottom rubber are
    # unchanged even when their contour is hard to separate from the road.
    arc = (y < wheel_dims[1]-.05) & (x > wheel_dims[0]-.12) & (x < wheel_dims[0]+.13)
    wheel_edge = reclaimed & wheel_outer & ~lamp_edge & arc
    def feather(mask):
        img = Image.fromarray(mask.astype(np.uint8)*255)
        return np.asarray(img.filter(ImageFilter.GaussianBlur(.65))) * mask
    lamp_edge_strength = feather(lamp_edge)
    wheel_edge_strength = feather(wheel_edge)
    edges = np.maximum(lamp_edge_strength, wheel_edge_strength)
    guard = ((old["guard"] > 0) & (edges == 0)) | (preserve & car)
    # Added protection also overrides the older editable area wherever
    # the measured lens or tire extends beyond its first approximation.
    paint = np.maximum(old["paint"], edges) * ~guard
    return dict(edges=edges,lamp_edge=lamp_edge_strength,wheel_edge=wheel_edge_strength,
                guard=guard.astype(np.uint8)*255,paint=paint.astype(np.uint8),
                lens_core=(lens&car).astype(np.uint8)*255,wheel_core=(wheel&car).astype(np.uint8)*255)


def chart(frames, boxes, arrays, file):
    picks = (32, 80, 114, 137)
    w,h = 342,143
    image = Image.new("RGB",(1070,695),"#edf4f0")
    draw=ImageDraw.Draw(image)
    name="/System/Library/Fonts/STHeiti Medium.ttc"
    def font(s):
        return ImageFont.truetype(name,s,index=1) if Path(name).is_file() else ImageFont.load_default(size=s)
    draw.text((16,11),"前灯眉线与轮拱｜只回填旧保护区外缘",font=font(31),fill="#153c3d")
    for i,label in enumerate(("同帧真实母版","紧贴灯芯与轮胎的保护区","从旧保护区放回的漆面")):
        draw.text((16+i*350,54),label,font=font(21),fill="#14635f")
    for n, f in enumerate(picks):
        bx0,by0,bx1,by1=boxes[f]
        width,height=bx1-bx0,by1-by0
        crop=(int(bx0+width*.18),int(by0+height*.24),int(bx1+1),int(by1+2))
        source=frames[f]
        guard=arrays["lens_core"][f]>0
        wheel=arrays["wheel_core"][f]>0
        lamps=arrays["lamp_edge"][f]>0
        arch=arrays["wheel_edge"][f]>0
        panels=((),((guard,(132,167,254)),(wheel,(180,143,250))),
                ((lamps,(249,191,85)),(arch,(104,232,191))))
        y=82+n*(h+8)
        for i,panel in enumerate(panels):
            picture=source.copy()
            for mask,color in panel:
                picture[mask]=np.rint(picture[mask]*.46+np.asarray(color)*.54)
            tile=Image.fromarray(picture).crop(crop)
            tile.thumbnail((w,h),Image.Resampling.LANCZOS)
            if tile.width < w and tile.height < h:
                scale=min(w/tile.width,h/tile.height)
                tile=tile.resize((int(tile.width*scale),int(tile.height*scale)),Image.Resampling.LANCZOS)
            x=16+i*350
            image.paste(tile,(x+(w-tile.width)//2,y+(h-tile.height)//2))
            if not i:
                draw.rectangle((x+2,y+1,x+57,y+22),fill="#194446")
                draw.text((x+7,y+2),f"F{f:03}",font=font(15),fill="white")
    image.save(file,quality=92,subsampling=0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime",type=Path,default=FRESH)
    p.add_argument("--evidence",type=Path,default=ROOT/"parts-evidence")
    args=p.parse_args()
    root=args.runtime
    frames=np.stack([np.asarray(Image.open(path).convert("RGB")) for path in sorted((root/"structure/frames").glob("*.png"))])
    receipt=json.loads(STRUCTURE.read_text())
    master_hash=file_hash(root/"sources/master.mp4")
    if receipt["h3_master_sha256"]!=master_hash:
        raise ValueError("Expected the same annotated six-second master")
    boxes=[entry["track_box"] for entry in receipt["frame_observations"]]
    directory=root/"paint-retake"
    initial=directory/"parts-masks.npz"
    with np.load(initial) as pack:
        masks={key:pack[key] for key in ("guard","glass","trim","car","paint")}
    data={}
    for i,(img,bounds) in enumerate(zip(frames,boxes,strict=True)):
        res=isolated_support(img,bounds,i,{k:v[i] for k,v in masks.items()})
        for key, arr in res.items():
            if key not in data:
                data[key]=np.zeros(frames.shape[:-1],np.uint8)
            data[key][i]=arr
    hit=data["edges"]>0
    old=masks["guard"]>0
    updated=data["guard"]>0
    assert int((hit&~old).sum())==0 and int((hit&updated).sum())==0
    assert not np.any(hit & ((data["lens_core"]>0)|(data["wheel_core"]>0)))
    target=directory/"edge-masks.npz"
    np.savez_compressed(target,**data)
    stats={}
    for key,array in data.items():
        sizes=(array>0).sum(axis=(1,2))
        stats[key]={"frame_count":int(np.count_nonzero(sizes)),"median":float(np.median(sizes)),
                    "min":int(sizes.min()),"max":int(sizes.max())}
    measure={"parent_mask_sha256":file_hash(initial),"edge_mask_sha256":file_hash(target),
             "master_sha256":master_hash,"scope":"near lamp and upper wheel arc, only previously protected pixels",
             "manual_anchor_frames":list(CORE_ANCHORS),"pixel_support":stats,
             "rescued_pixels_outside_old_guard":0,"rescued_pixels_overlap_new_guard":0}
    args.evidence.mkdir(exist_ok=True,parents=True)
    (args.evidence/"parts-edge-metrics.json").write_text(json.dumps(measure,indent=2)+"\n")
    chart(frames,boxes,data,args.evidence/"parts-edge-detail.jpg")
    print(target,flush=True)
    print(json.dumps(measure,indent=2))


if __name__=="__main__":
    main()

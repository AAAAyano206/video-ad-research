"""Screen a licensed still for material benchmarking before attempting any transfer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw

import highres_hdri_target as hdri
from parts import ANCHORS, component

HIGH, MATERIAL, REF, NORMAL = hdri.HIGH, hdri.MATERIAL, hdri.REF, hdri.normal
OUT = HIGH.WORK.parent/'highres-real-coat-source'
SOURCE = HIGH.WORK.parent/'highres-hdri/gain-0.86/red.mp4'
PHOTO_PAGE = 'https://commons.wikimedia.org/wiki/File:A_red_Porsche_Boxster_convertible.jpg'
PHOTO_ORIGINAL = 'https://upload.wikimedia.org/wikipedia/commons/3/3d/A_red_Porsche_Boxster_convertible.jpg'
PHOTO_SHA1 = 'aa55fcd3de44fc8dd081fb5e968d82be5c3ba005'
EXAMPLES = (64,104,134)
PHOTO_FRONT_TIP = 120
PHOTO_WHEELS = ((486,1195,302,303),(1643,1210,332,315))
PHOTO_DOOR = (1018,947,1185,1207)


def view_metrics(front,rear,nose):
    f_x,_,f_width,f_height = front
    r_x,_,r_width,r_height = rear
    axle = abs(f_x-r_x)
    return {'projected_axle_to_mean_wheel_height':axle/(.5*(f_height+r_height)),
            'front_to_rear_projected_wheel_width':f_width/r_width,
            'front_tip_to_wheel_normalized_by_axle':abs(f_x-nose)/axle}


def plausible_angles(tracks):
    ratios = {}
    for i in EXAMPLES:
        x0,y0,x1,y1 = tracks[i]['track_box']
        w,h = x1-x0,y1-y0
        wheels = []
        for k in (1,2):
            u,v,rx,ry,_ = component(ANCHORS,k,i)
            wheels.append((x0+w*u,y0+h*v,2.*w*rx,2.*h*ry))
        ratios[str(i)] = view_metrics(*wheels,x1)
    return ratios


def draw_evidence(out,still,red,photo_ratio,frozen):
    canvas = Image.new('RGB',(1500,782),'#eef4f6')
    draw = ImageDraw.Draw(canvas)
    font = MATERIAL.codec.font
    draw.text((18,10),'实拍车漆参考 · 视角与照明核对',font=font(32,True),fill='#193849')
    draw.text((18,57),'实拍与当前视频独立展示。实拍的门板能观察到漆面，但光照和视角均不同。',font=font(19),fill='#3b5d70')
    draw.text((18,101),'授权实拍 · 接近正侧面 · 城市阴天漫射光',font=font(21,True),fill='#294c60')
    draw.text((735,101),'当前样片 · 前侧斜视 · 海边暖光',font=font(21,True),fill='#294c60')
    crop = (98,725,2020,1394)
    photo = still.crop(crop)
    scale = 691/photo.width
    photo = photo.resize((691,round(photo.height*scale)),Image.Resampling.LANCZOS)
    left,top = 18,134
    canvas.paste(photo,(left,top))
    coords = [(left+scale*(x-crop[0]),top+scale*(y-crop[1])) for x,y,_,_ in PHOTO_WHEELS]
    draw.line(coords,fill='#f0e333',width=4)
    for x,y in coords:
        draw.ellipse((x-6,y-6,x+6,y+6),fill='#f0e333')
    box = tuple((left if i%2==0 else top)+scale*(q-crop[i%2]) for i,q in enumerate(PHOTO_DOOR))
    draw.rectangle(box,outline='#2ddba8',width=4)
    draw.text((18,401),'绿色框内能找到完整门板漆面。树枝和街景的反射集中在肩线附近。',font=font(17),fill='#34566b')
    draw.text((18,443),'轴距投影 ÷ 轮子平均高度',font=font(19,True),fill='#294c60')
    draw.text((18,478),f'实拍 {photo_ratio["projected_axle_to_mean_wheel_height"]:.2f} 倍',font=font(18),fill='#34566b')
    draw.text((18,523),'车头最前端至前轮中心的水平距离 ÷ 轴距投影',font=font(19,True),fill='#294c60')
    draw.text((18,557),f'实拍 {photo_ratio["front_tip_to_wheel_normalized_by_axle"]:.2f} 倍',font=font(18),fill='#34566b')
    draw.text((18,623),'两项都是画面里的比例，用来核对相机视角的差异。',font=font(17),fill='#34566b')
    for row,i in enumerate(EXAMPLES):
        frame = Image.fromarray(red[i]).resize((278,185),Image.Resampling.LANCZOS)
        canvas.paste(frame,(735,134+207*row))
        vals = frozen[str(i)]
        for j,line in enumerate((f'{i/24:.2f} 秒',
                f'投影轴距 / 轮高 {vals["projected_axle_to_mean_wheel_height"]:.2f}',
                f'前端距 / 投影轴距 {vals["front_tip_to_wheel_normalized_by_axle"]:.2f}')):
            draw.text((1031,151+207*row+38*j),line,font=font(18,j==0),fill='#34566b')
    canvas.save(out,quality=94,subsampling=0)


def run(out,source):
    out.mkdir(parents=True,exist_ok=True)
    photo_path = out/'commons-source.jpg'
    raw = photo_path.read_bytes()
    if hashlib.sha1(raw).hexdigest()!=PHOTO_SHA1:
        raise ValueError('The original photograph does not match the Wikimedia checksum')
    lineage = source.parent/'lineage.json'
    source_info = json.loads(lineage.read_bytes())
    geometry = json.loads((NORMAL.OUT/'receipt.json').read_bytes())
    master = REF.digest(MATERIAL.MASTER)
    original = REF.digest(source)
    if not (original==source_info['selected_picture_sha256'] and source_info.get('h3_direct_used_as_input') is False and
            master==source_info['master_sha256']==geometry['master_sha256'] and
            geometry['fixed_silver_tracking_sha256']==REF.digest(NORMAL.TRACK)):
        raise ValueError('Frozen current shot or geometry observations did not match their proof')
    still = Image.open(photo_path).convert('RGB')
    if still.size!=(2048,1536):
        raise ValueError('Expected original source size')
    frames = HIGH.read(source)
    tracks = json.loads(NORMAL.TRACK.read_bytes())['frame_observations']
    screening = plausible_angles(tracks)
    photo_ratio = view_metrics(*PHOTO_WHEELS,PHOTO_FRONT_TIP)
    proof = out/'focus.jpg'
    draw_evidence(proof,still,frames,photo_ratio,screening)
    result = {'photo_page':PHOTO_PAGE,'photo_original_url':PHOTO_ORIGINAL,'license':'CC0-1.0',
        'license_url':'https://creativecommons.org/publicdomain/zero/1.0/','commons_sha1':PHOTO_SHA1,
        'original_photo_file_sha256':REF.digest(photo_path),'original_photo_resolution':list(still.size),
        'master_sha256':master,'native_source_sha256':original,'native_lineage_sha256':REF.digest(lineage),
        'native_view_timecodes_seconds':[i/24 for i in EXAMPLES],
        'photo_approx_wheel_centers_and_diameters':PHOTO_WHEELS,'photo_approx_tip_x':PHOTO_FRONT_TIP,
        'photo_clean_paint_roi_for_inspection':list(PHOTO_DOOR),'photo_view_proxies':photo_ratio,
        'native_view_proxies':screening,'native_geometry_version_sha256':REF.digest(NORMAL.TRACK),
        'matched_viewpoint':False,'matched_lighting':False,'photo_is_static':True,'photo_color_managed_transfer_supported':False,
        'limitations':{'photo':'near broadside outdoor overcast in an urban setting; visible fence, trees and building reflection',
            'render':'front three-quarter moving coastal shot with directional warm horizon reflection',
            'camera':'Exif indicates auto exposure and white balance; a single rendered photograph does not calibrate incident light',
            'rationale':'The clean photographed strip is observable. The two different view and lighting conditions prevent shape/width transfer.'},
        'external_screening_reviewed':[
            {'photo_page':'https://commons.wikimedia.org/wiki/File:2007_Porsche_Boxster_in_Guards_Red,_Front_Left_(Hilton_Beach_2023).jpg',
             'observed':'closer front quarter viewpoint; hard direct sunlight, foliage reflections and mirror-cast shadow'},
            {'photo_page':'https://commons.wikimedia.org/wiki/File:2012-2016_Porsche_Boxster,_front-right.jpg',
             'observed':'more head-on and spotlit at night; little clean side-panel support'},
        ],
        'photographed_pixels_transferred_to_generated_video':False,
        'reference_sha256s':{},'figure_sha256':REF.digest(proof)}
    REF.dump(out/'receipt.json',result)
    print(json.dumps({k:result[k] for k in ('photo_view_proxies','native_view_proxies','matched_viewpoint','matched_lighting')},indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--source',type=Path,default=SOURCE)
    args = parser.parse_args()
    run(args.out.resolve(),args.source.resolve())

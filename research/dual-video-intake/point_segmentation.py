"""Local car instance and semantic component masks selected with one image point."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path
import time
import webbrowser

import cv2
import numpy as np
import onnxruntime as ort

PROTECTED=("glass","seal","light","wheel","hardware")
GROUPS=("paint","metal",*PROTECTED)
VEHICLES={"car","truck","bus"}
GLASS={"glass","front glass","back glass","front window","back window","windshield",
       "front windshield","rear window","side window","front left window","front right window",
       "back left window","back right window","window","side glass","rear glass"}
WHEELS={"wheel","front wheel","rear wheel","back wheel","tire"}
HARDWARE={"license plate","plate","side mirror","mirror","left mirror","right mirror",
          "grille","front grille","back grille","door handle","object"}


@dataclass
class Detection:
    name: str
    confidence: float
    box: tuple[int,int,int,int]
    mask: np.ndarray


class Model:
    def __init__(self,path: Path):
        options=ort.SessionOptions()
        options.intra_op_num_threads=3
        options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),options,providers=["CPUExecutionProvider"])
        self.input=self.session.get_inputs()[0]
        self.size=self.input.shape[-1]
        if not isinstance(self.size,int):
            self.size=640
        names=ast.literal_eval(self.session.get_modelmeta().custom_metadata_map["names"])
        self.names={int(k):v.lower().replace("_"," ").replace("-"," ") for k,v in names.items()}

    def detect(self,image,confidence=.20,classes=None):
        im_h,im_w=image.shape[:2]
        size=self.size
        scale=size/max(im_h,im_w)
        nh,nw=round(im_h*scale),round(im_w*scale)
        dy,dx=(size-nh)//2,(size-nw)//2
        canvas=np.full((size,size,3),114,np.uint8)
        canvas[dy:dy+nh,dx:dx+nw]=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_LINEAR)
        tensor=np.ascontiguousarray(canvas.transpose(2,0,1)[None],dtype=np.float32)/255.
        pred,mask_bank=self.session.run(None,{self.input.name:tensor})
        pred=pred[0]
        if pred.shape[0]==4+len(self.names)+mask_bank.shape[1]:
            pred=pred.T
        scores=pred[:,4:4+len(self.names)]
        cats=scores.argmax(axis=1)
        probs=scores[np.arange(len(pred)),cats]
        keep=probs>=confidence
        if classes is not None:
            keep&=np.isin(cats,[i for i,name in self.names.items() if name in classes])
        if not keep.any():
            return []
        pred,cats,probs=pred[keep],cats[keep],probs[keep]
        xywh=pred[:,:4].copy()
        xywh[:,:2]-=.5*xywh[:,2:]
        final=[]
        for cat in np.unique(cats):
            positions=np.flatnonzero(cats==cat)
            selected=cv2.dnn.NMSBoxes(xywh[positions].tolist(),probs[positions].tolist(),confidence,.45)
            final.extend(positions[np.asarray(selected,dtype=int).ravel()])
        prototype=mask_bank[0]
        bank=prototype.reshape(prototype.shape[0],-1)
        ph,pw=prototype.shape[1:]
        yy,xx=np.ogrid[:ph,:pw]
        output=[]
        for j in sorted(final,key=lambda i:float(probs[i]),reverse=True):
            x,y,w,h=xywh[j]
            mask=(pred[j,-len(prototype):]@bank).reshape(ph,pw)
            in_box=(xx>=x*pw/size)&(xx<(x+w)*pw/size)&(yy>=y*ph/size)&(yy<(y+h)*ph/size)
            up=cv2.resize(np.where(in_box,mask,-5.).astype(np.float32),(size,size))
            soft=cv2.resize(up[dy:dy+nh,dx:dx+nw],(im_w,im_h))
            bitmap=soft>0.
            if bitmap.sum()<10:
                continue
            box=cv2.boundingRect(bitmap.astype(np.uint8))
            output.append(Detection(self.names[int(cats[j])],float(probs[j]),box,bitmap))
        return output


def nearest_click(detections,point):
    x,y=point
    matching=[d for d in detections if d.mask[y,x]]
    if not matching:
        raise ValueError("Click falls outside the detected vehicle silhouette")
    return max(matching,key=lambda d:d.confidence)


def next_car(detections,previous):
    x,y,w,h=previous.box
    choice=None
    best=0.
    for d in detections:
        overlap=np.count_nonzero(d.mask & previous.mask)
        iou=overlap/max(np.count_nonzero(d.mask | previous.mask),1)
        a,b,c,e=d.box
        distance=math.hypot(a+c/2-x-w/2,b+e/2-y-h/2)/max(w,h)
        scale=min(c*e,w*h)/max(c*e,w*h)
        score=.75*iou+.25*max(0.,1.-distance)*scale
        if score>best:
            best,choice=score,d
    return choice if best>.20 else None


def clean(mask,minimum=16):
    n,labeled,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n==1:
        return mask
    sizes=stats[:,cv2.CC_STAT_AREA]>=minimum
    sizes[0]=False
    return sizes[labeled]


def base_parts(frame,car,detectors,*,split_rear=False):
    h,w=frame.shape[:2]
    x,y,bw,bh=car.box
    px,py=round(.09*bw),round(.11*bh)
    x0,y0=max(0,x-px),max(0,y-py)
    x1,y1=min(w,x+bw+px),min(h,y+bh+py)
    region=car.mask[y0:y1,x0:x1]
    roi=frame[y0:y1,x0:x1]
    # Use separate shape and part detectors. Parts must overlap this instance.
    masks={k:np.zeros(region.shape,bool) for k in ("glass","light","wheel","hardware")}
    if split_rear:
        masks.update({name:np.zeros(region.shape,bool) for name in
                      ("rear_glass","front_side","rear_side","rear_light","paint_skin","roof_skin")})
        silhouette_margin = cv2.dilate(region.astype(np.uint8), np.ones((7,7),np.uint8)) > 0
    groups={}
    for model in detectors:
        for det in model.detect(roi,.19):
            bitmap=det.mask
            if np.count_nonzero(bitmap & region)<.60*np.count_nonzero(bitmap):
                continue
            name=det.name
            if split_rear:
                material={
                    "back windshield":"rear_glass","back glass":"rear_glass",
                    "front window":"front_side","back window":"rear_side",
                    "tail light":"rear_light","back light":"rear_light",
                    "back left light":"rear_light","back right light":"rear_light",
                }.get(name)
                if material is not None:
                    masks[material]|=bitmap & region
                if name == "roof":
                    masks["roof_skin"] |= bitmap & silhouette_margin
                if any(part in name for part in ("door", "fender", "quarter panel", "roof", "trunk", "tailgate")):
                    masks["paint_skin"] |= bitmap & silhouette_margin
            if name in GLASS or any(s in name for s in ("window","glass","windshield")):
                name="glass"
            elif name in WHEELS or "wheel" in name:
                name="wheel"
            elif "light" in name or "lamp" in name:
                name="light"
            elif name in HARDWARE or "plate" in name or name=="rocker panel":
                name="hardware"
            else:
                continue
            # Fuse confident agreement without adding a second mask for the same pixels.
            masks[name]|=bitmap & region
            groups[name]=groups.get(name,0)+1
    result={}
    for key,value in masks.items():
        canvas=np.zeros((h,w),bool)
        canvas[y0:y1,x0:x1]=clean(value)
        result[key]=canvas
    result["car"]=car.mask
    return result,groups


def optical_states(source,key_masks):
    """Flow each labeled key in both directions and blend between keyframes."""
    gray=[cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY) for frame in source]
    h,w=gray[0].shape
    yy,xx=np.mgrid[:h,:w].astype(np.float32)
    keys=sorted(key_masks)
    names=tuple(key_masks[keys[0]])
    result={}
    flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    flow.setUseSpatialPropagation(True)

    def spread(start,stop,step):
        oldpos=start
        old=np.stack([key_masks[start][k] for k in names],axis=-1).astype(np.float32)
        registered={start:old}
        for i in range(start+step,stop+step,step):
            shift=flow.calc(gray[i],gray[oldpos],None)
            old=cv2.remap(old,xx+shift[:,:,0],yy+shift[:,:,1],cv2.INTER_LINEAR)
            registered[i]=old
            oldpos=i
        return registered

    for a,b in zip(keys,keys[1:]):
        forward=spread(a,b,1)
        backward=spread(b,a,-1)
        for i in range(a,b):
            t=(i-a)/(b-a)
            values=(1.-t)*forward[i]+t*backward[i]
            result[i]={k:values[...,c]>.47 for c,k in enumerate(names)}
    result[keys[-1]]=key_masks[keys[-1]]
    if list(sorted(result))!=list(range(len(source))):
        raise ValueError("Mask keys must include the first and last frame")
    return [result[i] for i in range(len(source))]


def refine(image,labels):
    car=labels["car"]
    size=np.count_nonzero(car)
    scale=np.clip(np.sqrt(size)/160.,.65,1.9)
    inner=labels["glass"] & car
    # Use the model's glass silhouette as the anchor. The narrow band
    # on its outside is protection for black seals, not a material label.
    distance=cv2.distanceTransform((~inner).astype(np.uint8),cv2.DIST_L2,5)
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype(np.float32)
    local=cv2.GaussianBlur(gray,(0,0),2.5*scale)
    seal=(distance>0)&(distance<=2.5*scale)&car
    dark_border=(distance>0)&(distance<=4.0*scale)&(gray+5<local)&car
    seal|=dark_border
    y=np.arange(gray.shape[0])[:,None]
    _,by,_,bh=cv2.boundingRect(car.astype(np.uint8))
    v=(y-by)/max(bh,1)
    rgb=image.astype(np.int16)
    red=(rgb[...,0]-rgb[...,1]>36)&(rgb[...,0]-rgb[...,2]>24)&(rgb[...,0]>74)&car & ~inner
    red_core=clean(red,10)
    glow=cv2.dilate(red_core.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
    # Limit dark portions of a predicted lens to its vicinity. This prevents
    # an oversized detection from labeling the adjoining pillar as a tail lamp.
    compact_light=red_core | (labels["light"] & glow)
    light=(cv2.dilate(compact_light.astype(np.uint8),np.ones((5,5),np.uint8))>0)&car
    dark_lower=gray<max(62.,.53*float(np.percentile(gray[car],70)))
    lower_trim=car & (v>.71) & (dark_lower | (v>.89))
    lower_trim=clean(lower_trim,15)
    wheel_edge=(cv2.dilate(labels["wheel"].astype(np.uint8),np.ones((5,5),np.uint8))>0)&car
    # Dark pixels at the bottom of an unresolved silhouette are held out from paint.
    hardware=(labels["hardware"]|lower_trim)&car&~(light|inner|seal|wheel_edge)
    guards={"light":light,"wheel":wheel_edge,"hardware":hardware}
    blocked=inner | seal | np.logical_or.reduce(tuple(guards.values()))
    covered=car & ~blocked
    metal=(distance>2.5*scale)&(distance<=8.5*scale)&covered
    paint=covered & ~metal
    return {"paint":paint,"metal":metal,"glass":inner,"seal":seal,**guards}


def collect(source,point,anchor,vehicle,detectors,stride,*,boundary_refiner=None):
    """Point selects one vehicle. The other frames and parts use model output."""
    indices=sorted(set(range(0,len(source),stride))|{anchor,len(source)-1})
    chosen={anchor:nearest_click(vehicle.detect(source[anchor],.2,VEHICLES),point)}
    for order in (list(reversed([i for i in indices if i<anchor])),[i for i in indices if i>anchor]):
        current=chosen[anchor]
        for i in order:
            found=next_car(vehicle.detect(source[i],.19,VEHICLES),current)
            if found is None:
                continue
            chosen[i]=current=found
    if 0 not in chosen or len(source)-1 not in chosen or max(np.diff(sorted(chosen)))>2*stride:
        raise ValueError("Vehicle instance track has a gap requiring review")
    keys={}
    support={}
    for i,car in chosen.items():
        keys[i],support[i]=base_parts(source[i],car,detectors,split_rear=boundary_refiner is not None)
    repair_intermittent_wheels(source,keys)
    dense=optical_states(source,keys)
    if boundary_refiner is not None:
        return boundary_refiner(source,dense),support
    return [refine(frame,labels) for frame,labels in zip(source,dense,strict=True)],support


def repair_intermittent_wheels(source,keys):
    """Use observed wheel masks on adjacent frames when a small wheel drops out."""
    times=sorted(keys)
    reliable=[i for i in times if keys[i]["wheel"].sum()>.035*keys[i]["car"].sum()]
    if not reliable:
        return
    gray=[cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY) for frame in source]
    y,x=np.mgrid[:gray[0].shape[0],:gray[0].shape[1]].astype(np.float32)
    flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    for i in times:
        if i in reliable:
            continue
        anchor=min(reliable,key=lambda j:abs(j-i))
        if abs(anchor-i)>48:
            continue
        mask=keys[anchor]["wheel"].astype(np.float32)
        step=1 if i>anchor else -1
        for j in range(anchor+step,i+step,step):
            vector=flow.calc(gray[j],gray[j-step],None)
            mask=cv2.remap(mask,x+vector[...,0],y+vector[...,1],cv2.INTER_LINEAR)
        keys[i]["wheel"]|=(mask>.35)&keys[i]["car"]


def click_in_browser(image_file: Path,image_width,image_height):
    """The local picker accepts one press and closes its HTTP socket."""
    start=time.perf_counter()
    result={}
    html="""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>选择目标车</title><style>body{margin:24px;background:#10212b;color:white;font:17px system-ui}
img{max-width:100%;height:auto;cursor:crosshair;display:block;margin-top:10px}</style>
<span id="status">在目标车的车身上点一下</span><img src="/frame" alt="待标注视频帧">
<script>const view=document.querySelector('img');view.addEventListener('pointerdown',event=>{
const rect=view.getBoundingClientRect();const x=Math.floor((event.clientX-rect.left)*view.naturalWidth/rect.width);
const y=Math.floor((event.clientY-rect.top)*view.naturalHeight/rect.height);
fetch('/point',{method:'POST',body:JSON.stringify([x,y])}).then(r=>{
if(r.ok){document.querySelector('#status').textContent='目标车已选中';view.style.cursor='default';}
});},{once:true});</script></html>"""

    class Picker(BaseHTTPRequestHandler):
        def send(self,content_type,payload):
            self.send_response(200)
            self.send_header("Content-Type",content_type)
            self.send_header("Content-Length",str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path=="/frame":
                self.send("image/png",image_file.read_bytes())
            elif self.path=="/":
                self.send("text/html; charset=utf-8",html.encode("utf-8"))
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path!="/point" or int(self.headers.get("Content-Length","0"))>64:
                self.send_error(400)
                return
            try:
                x,y=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if type(x) is not int or type(y) is not int or not 0<=x<image_width or not 0<=y<image_height:
                    raise ValueError("Point outside image")
            except (ValueError,TypeError,KeyError):
                self.send_error(400)
                return
            result.update(point=(x,y),wall_seconds=time.perf_counter()-start)
            self.send("text/plain",b"OK")

        def log_message(self,*_):
            pass

    with HTTPServer(("127.0.0.1",0),Picker) as server:
        server.timeout=1
        url=f"http://127.0.0.1:{server.server_port}/"
        print(url,flush=True)
        webbrowser.open(url)
        while not result:
            server.handle_request()
    return result

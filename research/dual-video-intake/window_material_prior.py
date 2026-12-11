"""Track coarse material evidence alongside the part-instance masks."""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from point_segmentation import optical_states

DMS_LABELS = (1,2,3,4,5,6,7,8,9,10,11,12,13,15,16,17,18,19,20,21,23,
              24,26,27,29,30,32,33,34,35,36,37,38,39,41,43,44,46,47,48,49,50,51,52,53,56)
DMS_BLACK = tuple(DMS_LABELS.index(i) for i in (34,35))
DMS_METAL = tuple(DMS_LABELS.index(i) for i in (26,29))
DMS_GLASS = tuple(DMS_LABELS.index(i) for i in (20,33))
MEAN = np.array([.485,.456,.406], np.float32)
STD = np.array([.229,.224,.225], np.float32)


def material_keys(frames, shapes, weights: Path, stride=6):
    import torch

    torch.set_num_threads(4)
    model = torch.jit.load(str(weights),map_location="cpu").eval()
    keys = {}
    indices = sorted(set(range(0,len(frames),stride))|{len(frames)-1})
    for i in indices:
        marks = shapes[i]
        active = marks["rear_glass"] | marks["front_side"] | marks["rear_side"] | marks["rear_light"]
        if not active.any():
            active=marks["car"]
        x,y,w,h=cv2.boundingRect(active.astype(np.uint8))
        p=max(14,round(0.10*h))
        h0,w0=frames[i].shape[:2]
        box=np.s_[max(0,y-p):min(h0,y+h+p),max(0,x-p):min(w0,x+w+p)]
        tile=frames[i][box]
        h,w=tile.shape[:2]
        size=(max(32,round(w/max(w,h)*512/16)*16),max(32,round(h/max(w,h)*512/16)*16))
        expanded=cv2.resize(tile,size,interpolation=cv2.INTER_CUBIC).astype(np.float32)/255.
        chw=np.ascontiguousarray(((expanded-MEAN)/STD).transpose(2,0,1)[None])
        with torch.inference_mode():
            classes=model(torch.from_numpy(chw))[0][0,0].numpy().astype(np.uint8)
        decoded=cv2.resize(classes,(w,h),interpolation=cv2.INTER_NEAREST)
        frame={}
        for name,labels in (("rubber_like",DMS_BLACK),("paint_like",DMS_METAL),("glass_like",DMS_GLASS)):
            frame[name]=np.zeros((h0,w0),bool)
            frame[name][box]=np.isin(decoded,labels)
        keys[i]=frame
    return optical_states(frames,keys)

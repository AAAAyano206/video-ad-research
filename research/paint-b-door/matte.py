"""Limit the frozen B correction to the tracked painted door interior."""
from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARTS = ROOT/'.runtime/fresh100/paint-retake/parts-masks.npz'
SAMPLES = (64, 104, 134)
SHAPE = (144, 256, 384)

sys.path.insert(0, str(HERE.parent/'paint-retake'))
from quality import PROTOCOL, frame_boxes, read


def source_parts():
    with np.load(PARTS, allow_pickle=False) as archive:
        return {k: archive[k] for k in ('door', 'fender', 'shoulder', 'glass', 'wheels', 'lamps')}


def protected_scopes(guard, parts=None):
    """Masks used to verify exact protected RGB before final video compression."""
    if guard.shape != SHAPE or not np.isfinite(guard).all():
        raise ValueError('Expected the original tracked protection matte')
    if parts is None:
        parts = source_parts()
    hood = parts['fender'] > 0
    for i, (x0, y0, x1, y1) in enumerate(frame_boxes(read(PROTOCOL))['hood']):
        hood[i, y0:y1, x0:x1] = True
    return {'hood': hood, 'shoulder': parts['shoulder'] > 0, 'glass': parts['glass'] > 0,
            'wheels': parts['wheels'] > 0, 'lamps': parts['lamps'] > 0, 'detail': guard > .08}


def door_scope(paint, guard):
    """Return the [144,256,384] soft door-only support on the frozen B shot."""
    if paint.shape != SHAPE or not np.isfinite(paint).all() or paint.min()<0 or paint.max()>1:
        raise ValueError('Expected the frozen B paint matte in [0,1]')
    parts = source_parts()
    protected = np.logical_or.reduce(list(protected_scopes(guard, parts).values()))
    door = parts['door'].astype(np.float32)/255.
    scope = np.minimum(paint, door).astype(np.float32, copy=False)
    # One-pixel buffer at adjacent panels and trim. Dilation is per frame,
    # using the existing tracked component masks so the edit follows the car.
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for i, frame_protect in enumerate(protected):
        distance = cv2.distanceTransform((~frame_protect).astype(np.uint8), cv2.DIST_L2, 3)
        near_edge = np.clip(distance/2.7, 0., 1.)
        scope[i] *= near_edge*near_edge*(3.-2.*near_edge)
        scope[i][cv2.dilate(frame_protect.astype(np.uint8), kernel)>0] = 0.
    if not np.all(np.any(scope>0, axis=(1, 2))) or np.any(scope[protected]):
        raise ValueError('Tracked scope vanished or crossed a blocked component')
    return scope

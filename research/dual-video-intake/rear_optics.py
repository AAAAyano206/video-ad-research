"""Protect optical and hardware regions missed by coarse rear-view part masks."""
from __future__ import annotations

import cv2
import numpy as np

from rear_boundary import dilate
from rear_material_scope import component_masks, delta_distance


def rear_pair(image, labels, glass):
    """Find two separated red lens cores below the tracked rear window."""
    x, y, width, height = cv2.boundingRect(glass.astype(np.uint8))
    if width < 32 or height < 20:
        return None
    yy, xx = np.ogrid[:glass.shape[0], :glass.shape[1]]
    red, green, blue = np.moveaxis(image.astype(np.int16), -1, 0)
    lens = ((red > 88) & (red-green > 44) & (red-blue > 39)
            & (green-blue < 62) & labels['car'] & (yy > y+.82*height)
            & (yy < y+2.25*height) & (xx > x-.48*width) & (xx < x+1.48*width))
    center = x+.49*width
    regions = component_masks(lens, max(14, round(.0014*width*height)))
    left = [part for part in regions if np.where(part)[1].mean() < center]
    right = [part for part in regions if np.where(part)[1].mean() >= center]
    if not left or not right:
        return None
    return max(left, key=np.count_nonzero), max(right, key=np.count_nonzero)


def optical_additions(image, labels, result, rear, rail):
    """Respect amber flare, pale plates and connected rubber using the source."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    car = labels['car']
    optics = result['glass'] | result['seal']
    scale = np.clip(cv2.boundingRect(car.astype(np.uint8))[3]/195., .55, 1.55)
    black = (gray < 90) & (np.ptp(image, axis=-1) < 32)
    near_window = ((delta_distance(optics) <= max(7., 10.4*scale))
                   | (delta_distance(rail) <= max(4., 6.4*scale)))
    local = cv2.GaussianBlur(gray.astype(np.float32),(0,0),2.8*scale)
    # A dark seal can be on the far side of a narrow bright chrome strip.
    # Follow the adjoining dark ridge without freezing dim paint elsewhere.
    ridge = black & ((gray+9 < local) | (gray < 50)) & near_window
    seal = dilate(ridge,1) & (gray < 104) & car & ~result['glass']
    lamps = np.zeros_like(car)
    hardware = np.zeros_like(car)
    pair = rear_pair(image, labels, rear)
    if pair is None:
        return seal, lamps, hardware

    red, green, blue = np.moveaxis(image.astype(np.int16), -1, 0)
    yellow = (red > 176) & (green > 107) & (red-blue > 39) & (green-blue > 25)
    near = max(3, round(6*scale))
    for core in pair:
        lane = dilate(core, near*3) & car & ~dilate(optics,2)
        # A near-white bulb center has no hue. Restore it only when it
        # touches the shared amber component in the observed lamp lane.
        for group in component_masks(lane & (yellow | (gray >= 232)), 5):
            if (group & yellow & dilate(core,2*near)).any():
                lamps |= dilate(group,max(2,round(2.*scale))) & lane
        lamps |= dilate(core,max(2,round(2.5*scale))) & lane

    yy,xx = np.ogrid[:car.shape[0],:car.shape[1]]
    a,b = (np.asarray(np.where(core)).mean(axis=1) for core in pair)
    centerline = a[0]+(xx-a[1])*(b[0]-a[0])/max(b[1]-a[1],1.)
    between = (xx>a[1]) & (xx<b[1]) & (abs(yy-centerline)<max(14.,17.*scale))
    pale = (gray > 137) & (np.ptp(image,axis=-1)<57) & between & car
    for candidate in component_masks(pale, max(38,round(53*scale))):
        _, _, width, height = cv2.boundingRect(candidate.astype(np.uint8))
        if not (1.55*height < width < 6.3*height and width > 16*scale and height > 6*scale):
            continue
        points = np.column_stack(np.where(candidate)[::-1]).astype(np.int32)
        hull = np.zeros_like(gray)
        cv2.fillConvexPoly(hull,cv2.convexHull(points),1)
        hardware |= dilate(hull>0,max(3,round(3.8*scale))) & car & ~(lamps | result['light'] | optics)
    # A wide dark bumper strip below both lamps is hardware on older bodies.
    # Width and continuity keep small dark reflections on painted panels free.
    span = b[1]-a[1]
    below = ((yy-centerline>12*scale) & (yy-centerline<52*scale)
             & (xx>a[1]-.22*span) & (xx<b[1]+.22*span))
    for group in component_masks(black & below & car,20):
        _,_,width,height = cv2.boundingRect(group.astype(np.uint8))
        if width > .38*span and width > 5*height:
            hardware |= group & ~(lamps | result['light'] | optics)
    return seal & (~rail | (gray < 72)), lamps, hardware


def protect_rear_optics(source, labels, rear, result, rail):
    summary = []
    for i,(image, frame, glass) in enumerate(zip(source, labels, rear, strict=True)):
        original = {name: stack[i] for name,stack in result.items()}
        additions = optical_additions(image,frame,original,glass,rail[i])
        summary.append([int((area & ~original[name]).sum()) for name,area in
                        zip(('seal','light','hardware'),additions,strict=True)])
        for name, area in zip(('light','hardware','seal'),(additions[1],additions[2],additions[0]),strict=True):
            for other in original.keys()-{name}:
                original[other] &= ~area
            original[name] |= area
        rail[i] &= original['metal']
    return summary


def preserve_reflections(source, guidance, alpha, luma):
    """Bind recolored luminance to the photographed contrast and sharp glints."""
    for image,target,matte in zip(source,guidance,alpha,strict=True):
        original = image.astype(np.float32)
        edited = target.astype(np.float32)
        y = original @ luma
        local = cv2.GaussianBlur(y,(0,0),3.)
        highlight = np.clip((y-153.)/100.,0.,1.)
        edge = np.clip((y-local-9.)/40.,0.,1.)
        keep = matte*(.40+.28*highlight+.29*edge)
        luma_delta = (edited-original) @ luma
        lifted = edited-(keep*luma_delta)[...,None]
        target[:] = np.rint(np.clip(lifted,0,255)).astype(np.uint8)

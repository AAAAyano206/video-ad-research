"""Registered experimental badge designs in one H3 master shot."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "replacement-badge-closeup"
spec = importlib.util.spec_from_file_location("macro_badge_control", SOURCE / "control.py")
control = importlib.util.module_from_spec(spec)
spec.loader.exec_module(control)

COLORS = (
    ("wine", "酒红", (148, 43, 68), 1.5),
    ("copper", "古铜", (167, 79, 42), 3.0),
    ("amber", "琥珀", (175, 133, 41), 8.0),
    ("emerald", "翡翠", (39, 123, 82), 1.5),
    ("teal", "孔雀青", (47, 119, 130), 3.0),
    ("cobalt", "钴蓝", (49, 81, 169), 1.0),
    ("indigo", "群青", (69, 57, 144), -5.0),
    ("plum", "梅紫", (142, 63, 144), 1.5),
    ("pearl", "银白", (145, 148, 137), 13.0),
    ("graphite", "石墨", (81, 83, 86), -4.0),
)
# Normalized coordinates in the tracked shield. All ten are invented graphics.
MOTIFS = (
    ("bar", "横线", (((.25,.42),(.75,.42)),)),
    ("slash", "斜线", (((.29,.55),(.71,.29)),)),
    ("split", "双纹", (((.31,.34),(.69,.34)), ((.36,.53),(.64,.53)))),
    ("chevron", "折翼", (((.27,.33),(.5,.55),(.73,.33)),)),
    ("peak", "山峰", (((.27,.51),(.5,.29),(.73,.51)),)),
    ("pillars", "双柱", (((.38,.31),(.38,.58)), ((.62,.31),(.62,.58)))),
    ("diamond", "菱形", (((.50,.26),(.69,.42),(.50,.61),(.31,.42),(.50,.26)),)),
    ("cross", "交叉", (((.32,.31),(.68,.56)), ((.68,.31),(.32,.56)))),
    ("ring", "环形", ()),
    ("wing", "双翼", (((.27,.32),(.38,.52),(.50,.35),(.62,.52),(.73,.32)),)),
)
PALETTE = {name: (chinese, rgb, lightness) for name, chinese, rgb, lightness in COLORS}
ART = {name: (chinese, strokes) for name, chinese, strokes in MOTIFS}
ANCHOR = "graphite"
REFERENCE_STRENGTH = 1.09
DETAIL_SHARE = .53
STROKE_COLOR_CHROMA = .52
SCALE = 288


def order_rows():
    return [
        {"id": f"variant-{10 * i + j + 1:03d}", "color": color, "color_label": enamel,
         "motif": motif, "motif_label": graphic}
        for i, (color, enamel, _rgb, _lightness) in enumerate(COLORS)
        for j, (motif, graphic, _strokes) in enumerate(MOTIFS)
    ]


def draw_motif(name):
    surface = np.zeros((SCALE, SCALE), np.uint8)
    if name is None:
        return surface
    thickness = round(.052 * SCALE)
    if name == "ring":
        cv2.ellipse(surface, (SCALE // 2, round(.432 * SCALE)), (round(.168 * SCALE), round(.157 * SCALE)),
                    0, 0, 360, 255, thickness, cv2.LINE_AA)
    for line in ART[name][1]:
        path = np.rint(np.array(line) * SCALE).astype(np.int32)
        cv2.polylines(surface, [path], False, 255, thickness, cv2.LINE_AA)
    return surface


class Guides:
    def __init__(self, sized_source):
        target, self.lineage = control.provenance(sized_source)
        old_work = control.WORK / "control"
        self.tracking = json.loads((old_work / "control.json").read_text())
        registered = old_work / "controls.npz"
        if self.tracking["controls_sha256"] != control.sha(registered):
            raise ValueError("The frozen matte and its measured 144-frame registration disagree.")
        self.lineage["tracked_controls_sha256"] = control.sha(registered)
        self.original = control.read_video(sized_source)
        with np.load(registered, allow_pickle=False) as arrays:
            self.matte = arrays["matte"]
            self.guards = {key.removeprefix("guard_"): arrays[key] for key in arrays.files
                           if key.startswith("guard_")}
        self.boxes = np.asarray([row["bounds"] for row in self.tracking["per_frame"]], np.float32)
        self.recipes = []
        target_ab, _target_line, target_weight = control.donor_fields(target)
        teal_chip = np.median((target_ab / np.maximum(target_weight[..., None], .1))[target_weight > .9], axis=0)
        self.lineage["h3_actual_enamel_laba_b_median"] = teal_chip.tolist()
        self.donor = target
        source_corners = np.float32(((0, 0), (SCALE, 0), (SCALE, SCALE), (0, SCALE)))
        self.chips = {}
        for color, (_name, rgb, lightness) in PALETTE.items():
            sample = cv2.cvtColor(np.asarray([[rgb]], np.float32) / 255., cv2.COLOR_RGB2LAB)[0, 0, 1:]
            self.chips[color] = (.79 * sample + .21 * teal_chip, lightness)
        for i, (source, box) in enumerate(zip(self.original, self.boxes, strict=True)):
            x0, y0, x1, y1 = np.r_[np.floor(box[:2]), np.ceil(box[2:])].astype(int)
            roi = np.s_[y0:y1, x0:x1]
            corners = control.corners(box) - np.float32((x0, y0))
            size = (x1-x0, y1-y0)
            warped_target = cv2.getPerspectiveTransform(control.DONOR_BOX, corners)
            weight = cv2.warpPerspective(target_weight, warped_target, size)
            chromatic = cv2.warpPerspective(target_ab, warped_target, size) / np.maximum(weight[..., None], .08)
            texture = np.clip(chromatic - teal_chip, -7., 7.)
            raw = source[roi].astype(np.float32)/255.
            lab = cv2.cvtColor(raw, cv2.COLOR_RGB2LAB)
            glint = control.clamp_ease((lab[..., 0]-56.)/29.)
            art_transform = cv2.getPerspectiveTransform(source_corners, corners)
            self.recipes.append((roi, raw, lab, texture, glint, art_transform))
        self.transforms = {}
        for motif in (None, *ART):
            strokes = draw_motif(motif)
            self.transforms[motif] = [
                cv2.warpPerspective(strokes, matrix, raw.shape[1::-1]).astype(np.float32)/255.
                for _roi, raw, _lab, _texture, _glint, matrix in self.recipes
            ]

    def relevant_regions(self, frame, motif):
        roi, _raw, _lab, _texture, glint, _art_transform = self.recipes[frame]
        core = (self.matte[frame][roi] > .73) & (glint < .63)
        return roi, core, self.transforms[motif][frame]

    def local(self, frame, color, motif):
        roi, raw, lab, texture, glint, _art_transform = self.recipes[frame]
        matte = self.matte[frame][roi]
        ab, lightness = self.chips[color]
        desired = lab.copy()
        enamel = ab + .45 * texture
        influence = .93 - .78 * glint
        desired[..., 1:] += (enamel - desired[..., 1:]) * influence[..., None]
        desired[..., 0] += (lightness - 3.3) * (1.-glint)
        silver = self.transforms[motif][frame]
        # Preserve reflected chroma in the metal and vary brightness with the
        # original highlight. The small shadow is below the engraved stroke.
        shadow = cv2.GaussianBlur(silver, (0, 0), .83)
        shadow = np.pad(shadow[:-1], ((1, 0),(0, 0)))
        desired[..., 0] += (22.5 - 10.5 * glint) * silver - 3.8 * shadow * (1.-silver)
        neutral = .36 * lab[..., 1:]
        desired[..., 1:] += (neutral - desired[..., 1:]) * (STROKE_COLOR_CHROMA*silver)[..., None]
        desired[..., 0] = desired[..., 0].clip(0., 100.)
        rgb = cv2.cvtColor(desired, cv2.COLOR_LAB2RGB)
        return np.rint(255. * (raw + (rgb - raw) * matte[..., None]).clip(0., 1.)).astype(np.uint8)

    def video(self, color, motif):
        out = self.original.copy()
        for i, (roi, *_rest) in enumerate(self.recipes):
            out[i][roi] = self.local(i, color, motif)
        return out

"""Unbranded wheel construction profiles and physically shaded finish targets."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "replacement-wheel"))
from material import WheelMaterial, blend, radial_band, shade, smoothstep


@dataclass(frozen=True)
class Structure:
    code: str
    label: str
    groups: int
    roots: tuple[float, ...]
    tips: tuple[float, ...]
    root_width: float
    tip_width: float
    sweep: float
    dish: float


@dataclass(frozen=True)
class Finish:
    code: str
    label: str
    face: tuple[float, float, float]
    bevel: tuple[float, float, float]
    roughness: float
    clearcoat: float


STRUCTURES = (
    Structure("04-open", "四辐宽面", 4, (0.,), (0.,), .152, .101, .035, .27),
    Structure("05-star", "五辐直星", 5, (0.,), (0.,), .113, .077, .000, .34),
    Structure("05-fork", "五组分叉", 5, (0., 0.), (-.23, .23), .080, .043, .040, .37),
    Structure("05-twin", "五组平行双辐", 5, (-.27, .27), (-.17, .17), .045, .059, .010, .21),
    Structure("06-blade", "六辐弧刃", 6, (0.,), (0.,), .075, .112, .37, .37),
    Structure("06-split", "六组偏心分叉", 6, (0., 0.), (-.17, .26), .079, .035, -.19, .30),
    Structure("07-deep", "七辐深凹", 7, (0.,), (0.,), .094, .062, .028, .59),
    Structure("08-taper", "八辐外扩", 8, (0.,), (0.,), .067, .086, .005, .25),
    Structure("09-thin", "九辐轻量", 9, (0.,), (0.,), .071, .041, -.13, .31),
    Structure("05-triple", "五组三叉", 5, (-.10, 0., .10), (-.34, 0., .34), .079, .027, .02, .44),
)

FINISHES = (
    Finish("silver-cut", "亮银切削", (.31, .34, .38), (.53, .58, .62), .25, .90),
    Finish("graphite", "锻造石墨", (.120, .130, .146), (.31, .34, .38), .29, .73),
    Finish("black-gloss", "透亮钢琴黑", (.015, .017, .020), (.053, .060, .071), .24, 1.04),
    Finish("smoked-nickel", "烟灰镍", (.096, .117, .135), (.14, .18, .21), .39, .68),
    Finish("bronze-brown", "深橄榄铜", (.124, .082, .029), (.20, .14, .058), .34, .62),
    Finish("champagne", "浅香槟", (.43, .35, .23), (.59, .53, .39), .37, .54),
    Finish("titanium-blue", "钛蓝灰", (.071, .130, .201), (.19, .25, .32), .32, .80),
    Finish("copper", "缎纹赤铜", (.246, .100, .048), (.38, .22, .13), .33, .55),
    Finish("warm-pearl", "珠光暖白", (.55, .49, .43), (.60, .56, .50), .37, .51),
    Finish("ice-alloy", "冰银拉丝", (.205, .285, .356), (.26, .36, .43), .46, .56),
)


class CatalogWheel(WheelMaterial):
    """The original rim cue geometry with a replaceable spoke section and finish."""

    def __init__(self, structure, finish):
        super().__init__()
        self.structure = structure
        self.finish = finish
        self.spoke_families = structure.groups

    def _metal(self, u, v, radius, theta, phase, edge, light):
        structure, finish = self.structure, self.finish
        radial_x, radial_y = u / radius.clip(1e-5), v / radius.clip(1e-5)
        ones = np.ones_like(u)
        # The brake cavity and caliper occupy the same plane and light for
        # every design. Only the drilled rotor and attached rim can rotate.
        cavity = shade((.34 * radial_x, .34 * radial_y, .95 * ones),
                       (.007, .008, .010), light, .49, .035)
        brake = radial_band(radius, .25, .79, edge)
        machining = (.87 + .045 * np.sin(107 * radius)) * (
            .57 + .43 * smoothstep(.17, .73, -radial_y)
        )
        vent_rows = radial_band(radius, .60, .63, edge) + radial_band(radius, .68, .71, edge)
        vent = smoothstep(.78, .99, np.cos(17 * (theta - phase) - 19 * radius))
        rotor = shade((-.12 * radial_x, -.12 * radial_y, ones),
                      (.030, .032, .037), light, .43, .075)
        blend(cavity, rotor * (machining * (1. - .30 * vent * vent_rows))[..., None], brake)
        caliper = np.hypot((u + .58) / .143, (v - .10) / .257)
        hardware = shade((-.28 * ones, -.06 * ones, .95 * ones),
                         (.099, .028, .017), light, .45, .052)
        blend(cavity, hardware, (1. - smoothstep(.82, 1.04, caliper)) * brake)

        # Signed swept profiles give independent hub/tip structure.
        period = 2 * math.pi / structure.groups
        growth = smoothstep(.31, .95, radius)
        sector = (theta - phase - structure.sweep * growth + period / 2) % period - period / 2
        cross = np.full_like(radius, np.inf)
        for root, tip in zip(structure.roots, structure.tips, strict=True):
            local = (sector - root - growth * (tip - root)) * radius
            cross = np.where(abs(local) < abs(cross), local, cross)
        width = structure.root_width + growth * (structure.tip_width - structure.root_width)
        fraction = abs(cross) / width
        spokes = (1. - smoothstep(width - edge, width + edge, abs(cross))) * radial_band(radius, .14, .965, edge)
        bevel = np.sign(cross) * .78 * smoothstep(.49, .98, fraction)
        dish = structure.dish * (1. - .78 * growth)
        nx = -radial_y * bevel - dish * radial_x
        ny = radial_x * bevel - dish * radial_y
        nz = np.sqrt(np.maximum(.06, 1. - nx * nx - ny * ny))
        face = shade((nx, ny, nz), finish.face, light, finish.roughness, finish.clearcoat)
        metal = shade((nx, ny, nz), finish.bevel, light, max(.17, finish.roughness - .075), finish.clearcoat)
        edge_glint = radial_band(fraction, .63, 1.0, .14) * (.55 + .18 * growth)
        cutter = 1. + .031 * np.sin(177 * radius + 3. * sector) - .016 * np.cos(78 * fraction)
        blend(cavity, (face + edge_glint[..., None] * (metal - face)) * cutter[..., None], spokes)

        # Fixed bead geometry and lugs are shared across all compatible rims.
        groove = radial_band(radius, .90, .929, max(edge * .7, .007))
        blend(cavity, cavity * .53, groove * .76)
        lip = radial_band(radius, .927, .986, max(edge * .75, .007))
        profile = -.59 + 1.23 * smoothstep(.927, .981, radius)
        ring = shade((radial_x * profile, radial_y * profile,
                      np.sqrt(np.maximum(.08, 1. - profile**2))),
                     .53 * np.asarray(finish.bevel) + .47 * np.asarray(finish.face),
                     light, max(.19, finish.roughness - .055), finish.clearcoat)
        highlight = radial_band(radius, .948, .971, max(.006, .52 * edge))
        ring += (.052 * highlight * smoothstep(-.56, .69, -radial_y))[..., None]
        blend(cavity, ring, lip)
        blend(cavity, cavity * .51, radial_band(radius, .986, 1.026, max(.005, .51 * edge)))
        hub = shade((-.64 * u, -.64 * v, ones),
                    .58 * np.asarray(finish.face), light, .34, finish.clearcoat * .55)
        blend(cavity, hub, 1. - smoothstep(.216 - edge, .243 + edge, radius))
        lugs = (theta - phase + math.pi / 5) % (2 * math.pi / 5) - math.pi / 5
        bolt = np.hypot(radius - .164, .164 * lugs)
        blend(cavity, cavity * .37, 1. - smoothstep(.025 - edge, .032 + edge, bolt))
        blend(cavity, hub * 1.27, 1. - smoothstep(.012 - edge, .020 + edge, bolt))
        blend(cavity, hub * .84, 1. - smoothstep(.083 - edge, .098 + edge, radius))
        return cavity

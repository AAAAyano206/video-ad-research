"""An original, unbranded five-Y-spoke wheel used as a material guide.

Coordinates lie in the canonical front face of the wheel. The tire, wheel arch,
occluders and projected plane are supplied by the tracked master.
"""

from __future__ import annotations

import numpy as np


def smoothstep(low, high, value):
    factor = np.clip((value - low) / (high - low), 0.0, 1.0)
    return factor * factor * (3.0 - 2.0 * factor)


def radial_band(radius, inner, outer, edge):
    return smoothstep(inner - edge, inner + edge, radius) * (
        1.0 - smoothstep(outer - edge, outer + edge, radius)
    )


def blend(base, paint, alpha):
    base += (paint - base) * alpha[..., None]


def shade(normals, albedo, illumination, roughness=0.26, specular_gain=1.0):
    """Shade a forged or brushed metal under a sky, road and broad sun lobe."""
    normal = np.stack(normals, axis=-1).astype(np.float32)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-5)
    ndotl = np.clip(normal @ illumination, 0.0, 1.0)
    nz = normal[..., 2]
    reflected_y = 2.0 * nz * normal[..., 1]
    sky = 0.16 + 0.84 * smoothstep(-0.25, 0.73, -reflected_y)
    road = 1.0 - smoothstep(-0.08, 0.33, -reflected_y)
    sky_rgb = np.array((0.89, 0.97, 1.11), np.float32)
    road_rgb = np.array((0.62, 0.75, 0.88), np.float32)
    incident = (
        0.28
        + 0.54 * sky[..., None] * sky_rgb
        + 0.12 * road[..., None] * road_rgb
        + 0.25 * ndotl[..., None] * np.array((1.11, 1.02, 0.89), np.float32)
    )
    halfway = illumination + np.array((0.0, 0.0, 1.0), np.float32)
    halfway /= max(float(np.linalg.norm(halfway)), 1e-5)
    specular = np.clip(normal @ halfway, 0.0, 1.0) ** (2.0 / roughness**2)
    fresnel = (1.0 - nz.clip(0.0, 1.0)) ** 5
    return incident * np.asarray(albedo, dtype=np.float32) + specular_gain * (
        0.18 * specular + 0.07 * sky * fresnel
    )[..., None] * sky_rgb


class WheelMaterial:
    """Graphite forged Y-spoke material in intrinsic coordinates.

    The mesh, shading and textures are analytic and created in this project.
    There are no donor pixels, trademarks, or third-party textures. The wheel
    pose and physical adequacy still have to be established on the source shot.
    """

    spoke_families = 5
    outer_radius = 1.0
    nominal_light = (-0.36, -0.55, 0.75)

    def __init__(self, style="graphite-y", size=512):
        if style != "graphite-y":
            raise ValueError("Unknown wheel material")
        if not isinstance(size, int) or size < 16:
            raise ValueError("Preview sampling size must be an integer of at least 16")
        self.size = size

    def _edge(self, u, v):
        # Canonical pixel footprint also handles foreshortening and renders
        # small projected wheels without thin high-contrast aliasing.
        steps = []
        for axis in range(u.ndim):
            if u.shape[axis] > 1:
                step = np.hypot(np.diff(u, axis=axis), np.diff(v, axis=axis))
                valid = step[np.isfinite(step) & (step > 1e-7)]
                if valid.size:
                    steps.append(float(np.median(valid)))
        return np.clip(0.44 * max(steps, default=2.0 / self.size), 0.002, 0.065)

    def _metal(self, u, v, radius, theta, phase, edge, light):
        inv_radius = 1.0 / np.maximum(radius, 1e-5)
        radial_x, radial_y = u * inv_radius, v * inv_radius
        ones = np.ones_like(u)
        # Dished brake chamber and its face. The caliper stays fixed in the
        # camera-aligned wheel plane while the rotor ventilation details turn.
        rim_shadow = 1.0 - 0.58 * smoothstep(0.75, 0.94, radius)
        chamber = shade((0.33 * radial_x, 0.33 * radial_y, ones * 0.94),
                        (0.006, 0.007, 0.009), light, 0.45, 0.035) * rim_shadow[..., None]
        brake = radial_band(radius, 0.29, 0.79, edge)
        rotating_theta = theta - phase
        machining = 0.90 + 0.045 * np.sin(107.0 * radius) + 0.018 * np.cos(211.0 * radius)
        machining *= 0.50 + 0.50 * smoothstep(0.24, 0.73, -radial_y)
        brake_tone = shade((-0.12 * radial_x, -0.12 * radial_y, ones),
                           (0.022, 0.025, 0.028), light, 0.43, 0.075)
        brake_tone *= (rim_shadow * machining)[..., None]
        perforations = np.cos(18.0 * rotating_theta - 20.0 * radius)
        holes = smoothstep(0.83, 0.99, perforations) * (
            radial_band(radius, 0.60, 0.62, edge)
            + radial_band(radius, 0.69, 0.71, edge)
        )
        blend(chamber, brake_tone * (1.0 - 0.25 * holes[..., None]), brake)
        caliper = np.hypot((u + 0.59) / 0.14, (v - 0.11) / 0.26)
        caliper_tone = shade((ones * -0.27, ones * -0.06, ones * 0.93),
                             (0.078, 0.018, 0.012), light, 0.45, 0.075)
        blend(chamber, caliper_tone, (1.0 - smoothstep(0.84, 1.0, caliper)) * brake)

        # Five tapered webs split into two swept tips. Distances to the two
        # lobes stay in wheel units so the bevel follows the changing width.
        interval = 2.0 * np.pi / self.spoke_families
        sector = (rotating_theta + 0.5 * interval) % interval - 0.5 * interval
        fork = 0.22 * smoothstep(0.43, 0.93, radius)
        center_sweep = 0.043 * smoothstep(0.30, 0.95, radius)
        cross = (np.abs(sector - center_sweep) - fork) * radius
        inner_width = 0.095 - 0.031 * smoothstep(0.18, 0.55, radius)
        width = inner_width - 0.020 * smoothstep(0.40, 0.95, radius)
        section = np.abs(cross) / np.maximum(width, 1e-5)
        spokes = (1.0 - smoothstep(width - edge, width + edge, np.abs(cross))) * (
            radial_band(radius, 0.11, 0.98, edge)
        )
        tangent_x, tangent_y = -radial_y, radial_x
        # The two edge bevels exchange highlights as the wheel turns under a
        # fixed overhead light and keep an unpainted machined edge visible.
        bevel = smoothstep(0.47, 0.96, section)
        slope = np.sign(cross) * bevel * 0.77
        dish = 0.37 - 0.29 * smoothstep(0.29, 0.95, radius)
        nx = tangent_x * slope - dish * radial_x
        ny = tangent_y * slope - dish * radial_y
        nz = np.sqrt(np.maximum(0.06, 1.0 - nx * nx - ny * ny))
        graphite = shade((nx, ny, nz), (0.125, 0.132, 0.145), light, 0.27)
        machined = shade((nx, ny, nz), (0.34, 0.37, 0.40), light, 0.21)
        facet = 0.54 * radial_band(section, 0.62, 1.0, 0.16) * (
            0.62 + 0.38 * smoothstep(0.19, 0.9, radius)
        )
        spokes_rgb = graphite + facet[..., None] * (machined - graphite)
        spun = 1.0 + 0.047 * np.sin(186.0 * radius + 3.0 * sector) - 0.028 * np.cos(78.0 * section)
        blend(chamber, spokes_rgb * spun[..., None], spokes)

        # A dark trough, then a narrow satin ring set behind the tire bead.
        groove = radial_band(radius, 0.87, 0.921, max(edge * 0.72, 0.007))
        blend(chamber, chamber * 0.64, groove * 0.64)
        lip = radial_band(radius, 0.925, 0.985, max(0.008, edge * 0.76))
        profile = -0.60 + 1.26 * smoothstep(0.926, 0.981, radius)
        rim = shade((radial_x * profile, radial_y * profile,
                     np.sqrt(np.maximum(0.08, 1.0 - profile**2))),
                    (0.19, 0.207, 0.221), light, 0.23)
        lip_highlight = radial_band(radius, 0.948, 0.971, max(edge * 0.53, 0.005))
        rim += 0.080 * (lip_highlight * smoothstep(-0.66, 0.63, -radial_y))[..., None]
        blend(chamber, rim, lip)
        recess = radial_band(radius, 0.985, 1.012, max(0.005, edge * 0.51))
        blend(chamber, chamber * 0.46, recess)

        hub = 1.0 - smoothstep(0.215 - edge, 0.239 + edge, radius)
        hub_tone = shade((-0.67 * u, -0.67 * v, ones),
                         (0.071, 0.081, 0.095), light, 0.31, 0.53)
        blend(chamber, hub_tone, hub)
        lug = np.sqrt((radius - 0.162) ** 2 + (0.162 * sector) ** 2)
        blend(chamber, chamber * 0.33, 1.0 - smoothstep(0.027 - edge, 0.032 + edge, lug))
        blend(chamber, hub_tone * 1.18, 1.0 - smoothstep(0.015 - edge, 0.019 + edge, lug))
        cap = 1.0 - smoothstep(0.088 - edge, 0.103 + edge, radius)
        blend(chamber, hub_tone * (0.77 + 0.30 * radial_band(radius, 0.063, 0.088, edge))[..., None],
              cap)
        return chamber

    def render(self, u, v, phase, *, light=nominal_light, exposure=1.0, angular_blur=0.0):
        """Return float32 display RGB [0, 255] for projectively mapped points.

        Positive phase rotates clockwise for the y-down coordinates. The light
        vector is (right, down, towards the camera), fixed independently of
        phase. Angular blur is a full shutter arc in radians, around phase.
        RGB outside radius 1 is padding and must not be composited.
        """
        u = np.asarray(u, dtype=np.float32)
        v = np.asarray(v, dtype=np.float32)
        if u.shape != v.shape or not np.all(np.isfinite(u)) or not np.all(np.isfinite(v)):
            raise ValueError("Coordinates must be same-sized finite arrays")
        illumination = np.array(light, dtype=np.float32, copy=True)
        if illumination.shape != (3,) or not np.all(np.isfinite(illumination)) or not np.any(illumination):
            raise ValueError("Light must be a finite nonzero 3-vector")
        if not np.isfinite([phase, exposure, angular_blur]).all() or exposure <= 0 or angular_blur < 0:
            raise ValueError("Phase, exposure and shutter arc must be finite")
        illumination /= np.linalg.norm(illumination)
        radius = np.hypot(u, v)
        theta = np.arctan2(v, u)
        edge = self._edge(u, v)
        phase = float(phase) % (2.0 * np.pi)
        if angular_blur < 0.014:
            samples = [phase]
        else:
            arc = min(float(angular_blur), 2.0 * np.pi / self.spoke_families)
            count = min(11, 3 + 2 * int(arc / 0.12))
            samples = phase + arc * ((np.arange(count) + 0.5) / count - 0.5)
        rgb = sum(self._metal(u, v, radius, theta, radians, edge, illumination) for radians in samples)
        linear = np.clip(float(exposure) * rgb / len(samples), 0.0, 1.0)
        srgb = np.where(linear < 0.0031308, 12.92 * linear,
                        1.055 * linear**(1.0 / 2.4) - 0.055)
        return (255.0 * srgb).astype(np.float32)

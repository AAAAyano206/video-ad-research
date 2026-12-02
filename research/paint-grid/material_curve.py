"""Shared linear-light paint response that retains the photographed contrast."""
from __future__ import annotations

import numpy as np


def preserve_surface_contrast(rgb, luminance, pigment, ref):
    # Offsetting exposure in display luminance, instead of multiplying the
    # entire panel, preserves broad door shading and narrow clearcoat ridges.
    exposed = ref.to_rgb(rgb)
    current = exposed @ ref.LUMA
    source = ref.to_rgb(luminance)
    body_reflectance = np.sqrt(pigment @ ref.LUMA)
    shift = np.clip(.21 * (body_reflectance - .80), -.115, .080)
    shadow_rolloff = .36 + .64 * ref.smoothstep(source, .06, .32)
    highlight_rolloff = 1. - .44 * ref.smoothstep(source, .59, .96)
    original_structure = source + shift * shadow_rolloff * highlight_rolloff
    level = (.16 * current + .84 * original_structure).clip(.006, .985)
    chroma = exposed - current[..., None]
    chroma *= (.89 + .16 * ref.smoothstep(level, .11, .38))[..., None]
    # Maintain the luma and hue even near the gamut boundaries.
    positive = np.maximum(chroma.max(axis=-1), 1e-6)
    negative = np.maximum(-chroma.min(axis=-1), 1e-6)
    room = np.minimum((1. - level) / positive, level / negative)
    return level[..., None] + chroma * np.minimum(room, 1.)[..., None]

"""Transfer the optical response calibrated on the same-shot red experiment."""
from __future__ import annotations

import numpy as np


RED_RESPONSE = np.array((.76, .029, .041), dtype=np.float32)


def coat_parts(calibration, source, luma, ref):
    """Estimate pigment-independent illumination from the calibrated red shot."""
    red = ref.to_linear(calibration.astype(np.float32) / 255.)
    silver = ref.to_linear(source.astype(np.float32) / 255.)
    silver_chroma = np.clip(silver / np.maximum(luma[..., None], .025), .50, 1.65)
    tint = .73 + .27 * silver_chroma
    tint /= (tint @ ref.LUMA)[..., None]

    # The green band in the fitted red paint absorbs most diffuse light.
    # Estimate reflected green first and subtract its expected red component.
    green_residual = red[..., 1]
    diffuse = (red[..., 0] - green_residual * tint[..., 0] / tint[..., 1])
    diffuse /= RED_RESPONSE[0] - RED_RESPONSE[1] * tint[..., 0] / tint[..., 1]
    diffuse = np.maximum(diffuse, 0.)
    clearcoat = np.maximum(red - diffuse[..., None] * RED_RESPONSE, 0.)
    return clearcoat, diffuse


def calibrated_material(name, pigment, luma, clearcoat, diffuse, ref):
    if name == "ruby":
        pigment = RED_RESPONSE
    if name == "ivory":
        # A broad white diffuse reflection is brighter in shade than the
        # metallic source, and slightly warm instead of bare grey silver.
        pigment = np.array((1.66, 1.58, 1.44), dtype=np.float32)
        diffuse = .52 * diffuse + .48 * luma**.83
    if name == "slate":
        pigment = np.array((.22, .25, .31), dtype=np.float32)
    if name in ("cobalt", "teal"):
        # The silver master is itself cool, so the cool primers need
        # spectral absorption generous enough to stay distinguishable.
        pigment = pigment * np.array((.65, .88, 1.14), dtype=np.float32)
    material = diffuse[..., None] * pigment + clearcoat
    # Soft-clipping positive peaks preserves the tint of specular extremes.
    peak = material.max(axis=-1)
    knee = .81
    shoulder = knee + (1. - knee) * (1. - np.exp(-np.maximum(peak - knee, 0.) / (1. - knee)))
    compress = np.minimum(1., shoulder / np.maximum(peak, 1e-6))
    return ref.to_rgb(material * compress[..., None])

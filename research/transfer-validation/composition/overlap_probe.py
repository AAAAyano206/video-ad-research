"""Check whether two already signed scene branches may safely share a one-pass merge."""
from __future__ import annotations

import json

import numpy as np

from compose import ARCHIVES, HERE, QUALITY, read, ref, same


RULE = {
    "minimum_active_mask": .12,
    "minimum_target_rgb_mae": 4.,
    "minimum_shared_pixels": 64,
    "minimum_fraction_of_smaller_active_support": .05,
    "minimum_frames_with_overlapping_active_support": 15,
    "routing": "Hold for joint effect design when the two perceptible supports overlap in space and time.",
}


def main():
    mother = read(ref.WHEEL_REFERENCE/"hypit/mother.json")
    original = ref.native.high.read(same(ref.WHEEL_REFERENCE/"hypit"/mother["run"]/"sized-master.mp4",
                                        mother["outputs"][0]["source_sha256"]))
    controls = {}
    for kind in ("environment","weather"):
        record = read(QUALITY/"scene-weather/evidence"/f"{kind}-metrics.json")
        if (not record["strict_technical_and_local_objective_pass"]
                or record["input_binding"]["sized_source_sha256"] != mother["outputs"][0]["source_sha256"]):
            raise ValueError(f"{kind}: the approved scene branch is for a different mother")
        source = same(ARCHIVES/"scene-weather/guides"/kind/"controls.npz", record["controls_sha256"])
        with np.load(source,allow_pickle=False) as data:
            delta = data["guide"].astype(np.int16)-original
            controls[kind] = ((data["matte"] >= RULE["minimum_active_mask"])
                              & (np.abs(delta).mean(axis=-1) >= RULE["minimum_target_rgb_mae"]), delta,
                              record["controls_sha256"])
    first, first_delta, first_sha = controls["environment"]
    second, second_delta, second_sha = controls["weather"]
    shared = first & second
    count = shared.sum(axis=(1,2))
    smallest = np.minimum(first.sum(axis=(1,2)),second.sum(axis=(1,2)))
    fraction = count / np.maximum(smallest,1)
    relevant = (count>=RULE["minimum_shared_pixels"]) & (fraction>=RULE["minimum_fraction_of_smaller_active_support"])
    opposed = shared & (np.sum(first_delta.astype(np.float32)*second_delta,axis=-1)<0)
    result = {"scope":"joint support probe on two actual existing signed guides, without making a combined candidate",
              "rule":RULE, "control_sha256":{"environment":first_sha,"weather":second_sha},
              "shared_pixels_median":float(np.median(count)),
              "shared_pixels_p95":float(np.quantile(count,.95)),
              "relative_shared_support_p95":float(np.quantile(fraction,.95)),
              "substantial_overlap_frames":int(relevant.sum()),
              "opposed_color_targets_inside_the_overlap":int(opposed.sum()),
              "direct_merge_routed_to_joint_design": bool(int(relevant.sum())>=RULE["minimum_frames_with_overlapping_active_support"])}
    (HERE/"evidence/overlap-probe.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":
    main()

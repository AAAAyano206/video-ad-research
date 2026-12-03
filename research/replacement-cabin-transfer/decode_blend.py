"""On an idle research worker, decode one prepared A/B midpoint as an ablation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from identity_probes import A_NATIVE, B_NATIVE, CHECK_FRAMES, sheet
from prepare import ARCHIVE, HERE, PRIOR, ROOT, RUNTIME, SIZED_MOTHER, digest, evidence_inputs

sys.path.insert(0, str(HERE.parent / "replacement-wheel"))
from run import bounded_vae, deliver, dump, high, part_picture, prepare_master, state, stock_budget


def run(work, worker):
    cv2.setNumThreads(2)
    old = HERE / "evidence/blend-probe.json"
    facts = json.loads(old.read_text())
    midpoint = RUNTIME / "identity/blend-probe/midpoint.latent"
    source_latent = A_NATIVE / "original/code.latent"
    original_decode = A_NATIVE / "original/decode/hero.mp4"
    original_receipt = json.loads(original_decode.with_name("decode.json").read_text())
    if (digest(midpoint) != facts["midpoint_latent_sha256"]
            or digest(original_decode) != original_receipt["output_sha256"]
            or digest(source_latent) != original_receipt["input_sha256"]
            or digest(source_latent) != facts["shared_base_latent_sha256"]
            or digest(source_latent) != digest(B_NATIVE / "original/code.latent")):
        raise ValueError("The midpoint or its reused native baseline changed.")
    rows, _ = evidence_inputs()
    neutral = (ARCHIVE / "25201-empty/video.mp4", rows["25201-empty"]["video_sha256"])
    sized, _, _ = prepare_master(work, neutral)
    if digest(sized) != digest(SIZED_MOTHER):
        raise ValueError("Hypit produced a different source comparison grid.")
    pa = ROOT / ".runtime/replacement-cabin-v2/control/controls.npz"
    pb = RUNTIME / "controls.npz"
    with np.load(pa, allow_pickle=False) as a, np.load(pb, allow_pickle=False) as b:
        alpha = np.maximum(a["matte"], b["matte"])
    budget = stock_budget()
    moment = state(worker)
    # The real stock VAE verifies idle state, two device budgets and unchanged
    # resident processes both before and after the one native decode below.
    decoded, receipt = bounded_vae("decode", midpoint, work / "model", worker, moment["pids"], budget)
    if receipt["input_sha256"] != digest(midpoint) or receipt["output_sha256"] != digest(decoded):
        raise ValueError("The ModelArts VAE output changed its recorded lineage.")
    picture = high.read(sized)
    delta = high.read(decoded).astype(np.float32) - high.read(original_decode)
    sample = work / "midpoint.mp4"
    high.output(sample, part_picture(picture, alpha, delta), 0)
    dump(work / "native.json", {"master_sha256": neutral[1], "resident_processes_unchanged": True,
                                "decodes": {"midpoint": receipt}, "input_route": facts,
                                "baseline_decode_reused": original_receipt})
    dump(work / "candidates.json", {"midpoint": {"sha256": digest(sample), "native_decode": "midpoint",
                                                "highpass_guide_share": 0}})
    built = deliver(work, sample, work / "delivery", neutral)
    a = high.read(PRIOR / "cabin-variant.mp4")
    b = high.read(HERE / "evidence/passenger-b.mp4")
    middle = high.read(work / "delivery/replacement.mp4")
    if not built["audio"]["pcm_identical_to_source"] or middle.shape != a.shape or a.shape != b.shape:
        raise ValueError("The identity ablation changed audio or media timing.")
    sheet(work / "actual-midpoint-comparison.jpg", "真实 H3 VAE 的 A/B 中点解码 · 机制试验",
          {"副驾 A · 实际交付": a, "潜变量中点 · 实际解码": middle, "副驾 B · 实际交付": b},
          (134, 44, 254, 183))
    result = {"stage": "actual H3 VAE- and Hypit-rendered ablation; independently judge identity acceptance",
              "new_VAE_decode_count": 1, "new_H3_reference_calls": 0, "sampled_frames": list(CHECK_FRAMES),
              "ablation_latent_sha256": digest(midpoint), "actual_hypit": built, "modelarts_decode": receipt}
    dump(work / "midpoint-summary.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker", type=int, choices=(2, 4), required=True)
    cli.add_argument("--work", type=Path, default=RUNTIME / "identity/actual-midpoint")
    opts = cli.parse_args()
    run(opts.work, opts.worker)

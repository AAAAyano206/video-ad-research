"""Paired R2 development rerender with a source-annotated tail-lamp exclusion."""
import json
import platform
import sys
import tempfile
from pathlib import Path

import av
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
R2 = HERE.parent / "r2"
sys.path.insert(0, str(R2))
from paint_parts import annotation_polygons, audio_hash, decode, digest, red_support
from paint_v2 import check_encoded_video, render


def read(path):
    return json.loads(path.read_text())


def blue(frame):
    h, s, _ = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    return (h >= 90) & (h <= 135) & (s >= 50)


def run_case(path, output):
    case = path.stem
    annotations = read(path)
    lenses = [item for item in annotations["exclude"] if any(
        token in item.get("annotation", "").lower() for token in ("tail", "rear lens", "rear lamp")
    )]
    if not lenses:
        # Rainy cases have source polygons without part names. Only label the
        # original polygon tracks, bound to the exact, unchanged annotation file.
        labels = read(HERE / "source-lens-labels.json")[case]
        assert labels["sha256"] == digest(path)
        lenses = [annotations["exclude"][i] for i in labels["tail_lamp_exclude_indices"]]
    runs = R2 / "results" / "runs"
    source = runs / (case + "--base") / "video.mp4"
    auto = runs / (case + "--automatic")
    receipt = read(auto / "receipt.json")
    assert digest(source) == annotations["source_sha256"] == receipt["source_sha256"]
    assert digest(auto / "masks.npz") == receipt["mask_sha256"]
    assert digest(runs / (case + "--target") / "video.mp4") == receipt["donor_sha256"]
    frames, rate = decode(source)
    shape = frames[0].shape[:2]
    masks = np.stack([annotation_polygons(lenses, i, shape) for i in range(len(frames))])
    with np.load(auto / "masks.npz", allow_pickle=False) as archive:
        paint, protected = archive["paint"].astype(bool), archive["protected"].astype(bool)
    assert masks.shape == paint.shape == protected.shape
    assert not np.any(paint & protected)
    src_audio = audio_hash(source)
    src_red = np.stack([red_support(frame)[0] for frame in frames])
    measurement = (src_red & np.stack([cv2.erode(mask.astype(np.uint8), np.ones((3, 3),np.uint8)).astype(bool)
                                      for mask in masks]))
    counts = {}
    comparison_images = [frames[6]]
    for arm, allowed, keep in (("baseline", paint, protected),
                                ("assisted", paint & ~masks, protected | masks)):
        target = output / case / arm
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target) as tmp:
            tmp = Path(tmp)
            render(source, frames, {"paint": allowed, "protected": keep}, rate, receipt["target_hue"], tmp)
            video = tmp / "video.mp4"
            check_encoded_video(frames, rate, video)
            assert audio_hash(video) == src_audio
            decoded, _ = decode(video)
            counts[arm] = {
                "decoded_blue_inside_red_lamp_core": sum(int((blue(f) & roi).sum()) for f, roi in zip(decoded,measurement)),
                "sha256": digest(video),
            }
            comparison_images.append(decoded[6])
            video.replace(target / "video.mp4")
    if case == "dusk-service-bay-12104":
        # Center on the labelled inner lens at the same time as the archived review.
        inner = [item for item in lenses if item.get("annotation") == "near inner taillamp lens"]
        yy, xx = np.where(annotation_polygons(inner,6,shape))
        cx,cy = round(xx.mean()),round(yy.mean())
        crops = [f[max(0,cy-28):cy+28,max(0,cx-42):cx+42] for f in comparison_images]
        cv2.imwrite(str(output / "dusk-detail.jpg"),cv2.hconcat([
            cv2.resize(f,(336,224),interpolation=cv2.INTER_CUBIC) for f in crops]))
        cv2.imwrite(str(output / "dusk-full.jpg"),cv2.hconcat(comparison_images))
    return {"case":case, "status":"development_pair", "frames":len(frames),
            "source_sha256":receipt["source_sha256"],"mask_sha256":receipt["mask_sha256"],
            "annotation_sha256":digest(path),"donor_sha256":receipt["donor_sha256"],"hue":receipt["target_hue"],
            "roi_red_pixel_frames":int(measurement.sum()),
            "paint_mask_excluded_pixel_frames":int((paint & masks).sum()),"arms":counts}


def main():
    output=HERE / "results"
    output.mkdir(exist_ok=True)
    rows = [run_case(p,output) for p in sorted((R2/"annotations").glob("*-12[01][0-9][0-9].json"))]
    assert len(rows)==9
    scored=[r for r in rows if r["status"]=="development_pair"]
    result={"cohort":"R2 disclosed development cases", "python":platform.python_version(),
            "opencv":cv2.__version__,"av":av.__version__,"numpy":np.__version__,
            "pairs_rendered":len(scored),"strict_assessment":None,
            "total_core_red_pixel_frames":sum(r["roi_red_pixel_frames"] for r in scored),
            "decoded_blue_totals":{a:sum(r["arms"][a]["decoded_blue_inside_red_lamp_core"] for r in scored)
                                  for a in ("baseline","assisted")},"cases":rows}
    (output/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["pairs_rendered"],result["total_core_red_pixel_frames"],result["decoded_blue_totals"])


if __name__ == "__main__":
    main()

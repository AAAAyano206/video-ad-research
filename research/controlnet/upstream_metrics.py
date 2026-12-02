"""Read the pinned Gitee ControlNet training metrics and plot the published quality trend."""
import argparse
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont

from probe import COMMIT


def write_audit(upstream, destination):
    def git_show(relative):
        return subprocess.check_output(["git", "-C", str(upstream), "show", f"{COMMIT}:{relative}"])

    series = {}
    for step in range(100, 801, 100):
        path = f"docs/training-logs/eval-metrics/step-{step:08}-metrics.json"
        raw = json.loads(git_show(path))
        samples = {}
        for sample, data in raw["samples"].items():
            samples[sample] = {}
            for scale, scores in data["scales"].items():
                expected = min(scores["sat_ratio"], scores["sharp_ratio"])
                assert abs(expected - scores["health"]) <= 1e-9
                samples[sample][scale] = {key: scores[key] for key in ("sat_ratio", "std_ratio", "sharp_ratio", "health")}
        series[str(step)] = {"verdict": raw["verdict"], "samples": samples}
    tree = subprocess.check_output(["git", "-C", str(upstream), "ls-tree", "-r", "--name-only", COMMIT], text=True)
    weights = [path for path in tree.splitlines()
               if Path(path).suffix.lower() in {".pt", ".pth", ".safetensors", ".ckpt", ".bin", ".onnx"}]
    audit = {
        "provenance": "Collaborator Gitee archived image metrics; the project recomputed reported health from the stored ratios.",
        "commit": COMMIT,
        "sample_labels": {"000000": "corridor", "000001": "empty room"},
        "quality_proxy": "min(saturation ratio, sharpness ratio), relative to the collaborator's scale=0 image",
        "thresholds": {"OK_min": 0.85, "WATCH_min": 0.70},
        "collaborator_checkpoints_in_tracked_tree": weights,
        "report_steps": series,
    }
    (destination / "upstream-quality.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")

    figure = Image.new("RGB", (1180, 580), "#f2f6f6")
    painter = ImageDraw.Draw(figure)
    font = ImageFont.load_default(size=22)
    small = ImageFont.load_default(size=16)
    painter.text((35, 22), "Collaborator image training / frozen-base quality ratio", font=font, fill="#183d47")
    painter.text((35, 58), "Scale 1.0 for 2 fixed-condition images. Original metrics in Gitee. Ratio checks repeated locally.",
                 font=small, fill="#355660")
    x0, x1, y0, y1 = 84, 1130, 451, 112

    def x(step):
        return x0 + (int(step) - 100) * (x1 - x0) // 700

    def y(value):
        return y0 - value * (y0 - y1)

    for label, level, color in (("WATCH 0.70", 0.70, "#947332"), ("OK 0.85", 0.85, "#548577")):
        painter.line((x0, y(level), x1, y(level)), fill=color, width=2)
        painter.text((x0 + 12, y(level) - 20), label, font=small, fill=color)
    painter.line((x0, y0, x1, y0), width=2, fill="#b9c8c8")
    for label, value in (("0.0", 0), ("0.5", 0.5), ("1.0", 1)):
        painter.text((45, y(value) - 8), label, font=small, fill="#355660")
    for step in series:
        painter.text((x(step) - 14, y0 + 12), step, font=small, fill="#355660")
    for index, (sample, label, color) in enumerate(
        (("000000", "corridor", "#087d70"), ("000001", "empty room", "#bb653a"))
    ):
        points = [(x(step), y(value["samples"][sample]["scale_1.0"]["health"])) for step, value in series.items()]
        painter.line(points, fill=color, width=4)
        for cx, cy in points:
            painter.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=color)
        value = series["800"]["samples"][sample]["scale_1.0"]["health"]
        painter.text((x1 + 7, points[-1][1] - 9), f"{value:.3f}", font=small, fill=color)
        painter.text((91 + 145 * index, 502), label, font=small, fill=color)
    painter.text((91, 542), "Quality proxy only: min(saturation ratio, sharpness ratio). Does not score structure or video stability.",
                 font=small, fill="#355660")
    figure.save(destination / "upstream-quality.png", optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    write_audit(args.upstream, args.output)


if __name__ == "__main__":
    main()

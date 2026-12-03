#!/usr/bin/env python3
"""Audit the supplied Phase 1.1 donor package without running a model.

The audit reads only members inside the compressed package.  It re-computes
the recorded color-distance ratios, cross-checks the Step 1 CSV row, and
records exactly which visual assets are present for later provenance review.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import struct
import tarfile
from pathlib import Path
from typing import Any


PACKAGE_NAME = "h3_phase1_1_96pct_reproduction_v2"
VALIDATION_MEMBER = "records/phase1_1_validation_metrics.json"
EXTRA_STEPS_MEMBER = "records/phase1_1_extra_step_metrics.csv"
HIGH_LAYER_MEMBER = "records/phase1_1_high_layer_metrics.csv"
README_MEMBER = "README.md"
EPSILON = 1e-12


def package_member(path: str) -> str:
    return f"{PACKAGE_NAME}/{path}"


def read_member(archive: tarfile.TarFile, relative_path: str) -> bytes:
    member = archive.getmember(package_member(relative_path))
    extracted = archive.extractfile(member)
    if extracted is None:
        raise ValueError(f"Package member is not a regular file: {relative_path}")
    return extracted.read()


def read_json(archive: tarfile.TarFile, relative_path: str) -> dict[str, Any]:
    return json.loads(read_member(archive, relative_path).decode("utf-8"))


def read_csv(archive: tarfile.TarFile, relative_path: str) -> list[dict[str, str]]:
    text = read_member(archive, relative_path).decode("utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def close_enough(left: float, right: float) -> bool:
    return abs(left - right) <= EPSILON


def as_float(row: dict[str, str], key: str) -> float:
    value = row.get(key)
    if value is None:
        raise ValueError(f"CSV column is absent: {key}")
    return float(value)


def matching_row(
    rows: list[dict[str, str]], *, layer: int, step: int, mode: str, alpha: float
) -> dict[str, str]:
    matches = [
        row
        for row in rows
        if int(row["layer"]) == layer
        and int(row["step"]) == step
        and row["mode"] == mode
        and close_enough(float(row["alpha"]), alpha)
    ]
    if len(matches) != 1:
        raise ValueError(
            "Expected one CSV row for "
            f"layer={layer}, step={step}, mode={mode}, alpha={alpha}; found {len(matches)}"
        )
    return matches[0]


def png_identity(data: bytes) -> dict[str, Any]:
    signature = b"\x89PNG\r\n\x1a\n"
    result: dict[str, Any] = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "byte_count": len(data),
        "png_signature_valid": data.startswith(signature),
    }
    if not result["png_signature_valid"] or len(data) < 33:
        return result

    chunk_length = struct.unpack(">I", data[8:12])[0]
    chunk_type = data[12:16]
    if chunk_type != b"IHDR" or chunk_length != 13:
        result["ihdr_valid"] = False
        return result
    width, height, bit_depth, color_type, compression, filter_method, interlace = struct.unpack(
        ">IIBBBBB", data[16:29]
    )
    result.update(
        {
            "ihdr_valid": True,
            "width": width,
            "height": height,
            "bit_depth": bit_depth,
            "color_type": color_type,
            "compression_method": compression,
            "filter_method": filter_method,
            "interlace_method": interlace,
        }
    )
    return result


def audit_seed(seed: str, records: dict[str, Any]) -> dict[str, Any]:
    required_arms = ["red", "hidden", "random"]
    absent = [arm for arm in required_arms if arm not in records]
    if absent:
        raise ValueError(f"Seed {seed} is missing validation arms: {', '.join(absent)}")

    baseline = float(records["red"]["paint_lab_distance_to_blue"])
    hidden = float(records["hidden"]["paint_lab_distance_to_blue"])
    random = float(records["random"]["paint_lab_distance_to_blue"])
    if baseline <= 0:
        raise ValueError(f"Seed {seed} has a non-positive baseline distance")

    hidden_improvement = 1.0 - hidden / baseline
    random_improvement = 1.0 - random / baseline
    recorded_hidden = float(records["hidden"]["paint_improvement_fraction"])
    recorded_random = float(records["random"]["paint_improvement_fraction"])
    arm_summary = {
        arm: {
            "paint_lab_distance_to_blue": float(value["paint_lab_distance_to_blue"]),
            "paint_improvement_fraction_recorded": float(value["paint_improvement_fraction"]),
            "background_mae_from_red": float(value["background_mae_from_red"]),
            "wheel_mae_from_red": float(value["wheel_mae_from_red"]),
            "exact_red": bool(value["exact_red"]),
        }
        for arm, value in sorted(records.items())
    }
    result: dict[str, Any] = {
        "baseline_arm": "red",
        "improved_arm": "hidden",
        "random_control_arm": "random",
        "arms": arm_summary,
        "ratio_check": {
            "formula": "1 - improved_distance / baseline_distance",
            "baseline_distance": baseline,
            "improved_distance": hidden,
            "random_distance": random,
            "improved_improvement_fraction_calculated": hidden_improvement,
            "improved_improvement_percent_calculated": hidden_improvement * 100.0,
            "improved_improvement_fraction_recorded": recorded_hidden,
            "random_improvement_fraction_calculated": random_improvement,
            "random_improvement_percent_calculated": random_improvement * 100.0,
            "random_improvement_fraction_recorded": recorded_random,
            "improved_matches_recorded": close_enough(hidden_improvement, recorded_hidden),
            "random_matches_recorded": close_enough(random_improvement, recorded_random),
        },
    }
    if seed == "seed101":
        alpha_zero = records.get("alpha0")
        if alpha_zero is None:
            raise ValueError("seed101 is missing the alpha0 validation arm")
        result["alpha_zero_check"] = {
            "paint_lab_distance_matches_red": close_enough(
                float(alpha_zero["paint_lab_distance_to_blue"]), baseline
            ),
            "exact_red": bool(alpha_zero["exact_red"]),
            "background_mae_from_red": float(alpha_zero["background_mae_from_red"]),
        }
    return result


def audit_archive(archive_path: Path) -> dict[str, Any]:
    archive_sha256 = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    with tarfile.open(archive_path, "r:gz") as archive:
        names = sorted(member.name for member in archive.getmembers() if member.isfile())
        expected = [README_MEMBER, VALIDATION_MEMBER, EXTRA_STEPS_MEMBER, HIGH_LAYER_MEMBER]
        missing_expected = [path for path in expected if package_member(path) not in names]
        if missing_expected:
            raise ValueError(f"Archive is missing required records: {', '.join(missing_expected)}")

        validation = read_json(archive, VALIDATION_MEMBER)
        extra_steps = read_csv(archive, EXTRA_STEPS_MEMBER)
        high_layer = read_csv(archive, HIGH_LAYER_MEMBER)
        seed42 = audit_seed("seed42", validation["seed42"])
        seed101 = audit_seed("seed101", validation["seed101"])
        extra_step_one = matching_row(
            extra_steps, layer=49, step=1, mode="target_global", alpha=1.5
        )
        step_three = matching_row(high_layer, layer=49, step=3, mode="global", alpha=1.5)

        retained_pngs = [
            name
            for name in names
            if name.lower().endswith(".png") and not Path(name).name.startswith("._")
        ]
        source_figures = [
            name for name in retained_pngs if name.startswith(package_member("figures/"))
        ]
        figure_identity = {
            name.removeprefix(f"{PACKAGE_NAME}/"): png_identity(archive.extractfile(name).read())
            for name in source_figures
        }
    expected_distance = seed42["ratio_check"]["improved_distance"]
    expected_improvement = seed42["ratio_check"]["improved_improvement_fraction_recorded"]
    csv_distance = as_float(extra_step_one, "lab_distance_to_blue")
    csv_improvement = as_float(extra_step_one, "improvement_fraction")
    return {
        "schema_version": 1,
        "audit_kind": "arithmetic_and_asset_audit_only",
        "scope": {
            "performed": [
                "tar-member inventory",
                "recorded-distance arithmetic",
                "CSV-to-JSON consistency checks",
                "PNG container identity checks",
            ],
            "not_performed": [
                "model execution",
                "image metric recomputation from source outputs",
                "independent visual-quality judgement",
                "training or checkpoint validation",
            ],
        },
        "source_archive": {
            "filename": archive_path.name,
            "sha256": archive_sha256,
            "package_root": PACKAGE_NAME,
            "regular_file_count": len(names),
        },
        "metric_definition": {
            "reported_metric": "paint_lab_distance_to_blue",
            "color_statistic": "Euclidean norm between mask-mean colors in OpenCV uint8 Lab; target is the direct blue-reference output under the same seed.",
            "paint_roi": "Threshold original paint mask at >240 then erode with a 9x9 all-ones kernel.",
            "background_mae": "Mean absolute RGB channel difference from the same-seed red baseline outside the car mask (RGB 0-255).",
            "reported_improvement_formula": "1 - candidate_distance / red_baseline_distance",
            "reported_configuration": {
                "layer": 49,
                "step": 1,
                "mode": "target_global",
                "alpha": 1.5,
                "development_seed": 42,
                "held_out_seed": 101,
            },
            "interpretation_limit": "The ratio measures recorded target-color proximity. It does not itself establish non-target preservation or video performance.",
        },
        "validation_ratio_checks": {"seed42": seed42, "seed101": seed101},
        "extra_step_csv_cross_check": {
            "lookup": {"layer": 49, "step": 1, "mode": "target_global", "alpha": 1.5},
            "csv_lab_distance_to_blue": csv_distance,
            "validation_json_lab_distance_to_blue": expected_distance,
            "csv_improvement_fraction": csv_improvement,
            "validation_json_improvement_fraction": expected_improvement,
            "distance_matches": close_enough(csv_distance, expected_distance),
            "improvement_matches": close_enough(csv_improvement, expected_improvement),
            "step3_high_layer_reference": {
                "lookup": {"layer": 49, "step": 3, "mode": "global", "alpha": 1.5},
                "lab_distance_to_blue": as_float(step_three, "lab_distance_to_blue"),
                "improvement_fraction": as_float(step_three, "improvement_fraction"),
            },
        },
        "source_png_identity": {
            "retained_png_count": len(retained_pngs),
            "retained_figure_count": len(figure_identity),
            "figures": figure_identity,
            "conclusion": "The archive retains two PNG figures with hash and IHDR identities. The complete baselines, per-arm outputs, masks and mapping of the figures to original output hashes needed to recompute image metrics are absent.",
        },
        "missing_for_full_reproduction_audit": [
            "red and blue reference PNG inputs",
            "paint, car, and wheel masks (far-background ROI is derived from the car mask)",
            "complete, traceably mapped per-arm output PNG sets for seed42 and seed101",
            "per-arm request and response records with model revision and service configuration",
            "captured hidden states, donor delta, and same-norm random direction artifacts",
            "hook patch or exact source revision that implements the injection",
            "contact-sheet provenance mapping figure panels to output hashes",
            "video samples and temporal evaluation artifacts",
        ],
        "record_inventory": {
            "validation_metrics": VALIDATION_MEMBER,
            "extra_step_metrics": EXTRA_STEPS_MEMBER,
            "high_layer_metrics": HIGH_LAYER_MEMBER,
            "readme": README_MEMBER,
        },
    }


def main() -> None:
    repository_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=repository_root / ".research-archive" / "collaborator-inputs" / f"{PACKAGE_NAME}.tar.gz",
        help="Path to the supplied donor archive.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("donor-audit.json"),
        help="Path for deterministic JSON audit output.",
    )
    args = parser.parse_args()
    report = audit_archive(args.archive)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

"""Verify published literature files and run the public readbacks without writing."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVIDENCE = HERE / "evidence-manifest.json"
DOCUMENTS = HERE / "manuscript-manifest.json"


def check_fingerprints(manifest_path, section):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, expected in manifest[section].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError(f"File outside the publication checkout: {name}")
        with path.open("rb") as stream:
            sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha256 != expected:
            raise ValueError(f"Unexpected SHA-256 for {name}: {sha256}")
    print(f"Matched {len(manifest[section])} fingerprints from {manifest_path.name}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hash-only", action="store_true", help="compare only the released file fingerprints")
    parser.add_argument(
        "--cfv-source", type=Path,
        help="also reconstruct the CFV photo audit from the pinned test.zip or an extracted JPEG directory",
    )
    args = parser.parse_args()
    if args.hash_only and args.cfv_source is not None:
        parser.error("--cfv-source performs a numerical readback and cannot be combined with --hash-only")
    if args.cfv_source is not None:
        args.cfv_source = args.cfv_source.expanduser().resolve()
        if not args.cfv_source.exists():
            parser.error(f"CFV source does not exist: {args.cfv_source}")
    check_fingerprints(EVIDENCE, "evidence")
    if DOCUMENTS.is_file():
        check_fingerprints(DOCUMENTS, "documents")
    if args.hash_only:
        return
    for binary in ("ffmpeg", "ffprobe"):
        if not shutil.which(binary):
            parser.error(f"{binary} is required for the public media readback")
    command = [sys.executable, "-B", "research/paper/verify_evidence.py",
               "--media-dir", "automotive-ad-offline-demo/media/paint"]
    checked = json.loads(subprocess.check_output(command, cwd=ROOT))
    print(f"Matched {checked['paint']['actual_media_files_checked']} paint media files and archived metrics.",
          flush=True)
    structure_path = Path("research/followup-structure/peer-review")
    result = json.loads(subprocess.check_output(
        [sys.executable, "-B", structure_path / "readback.py"], cwd=ROOT))
    frozen = json.loads((ROOT / structure_path / "readback.json").read_text(encoding="utf-8"))
    if result != frozen:
        raise ValueError("The structure readback differs from the published frame pairs or badge ROI statistics.")
    print("Matched the published wheel-pair and badge-region readback.", flush=True)
    subprocess.run([sys.executable, "-B", "research/followup-scene/measure.py", "--check"],
                   cwd=ROOT, check=True)
    rain_path = Path("research/followup-scene/peer-review")
    subprocess.run([sys.executable, "-B", rain_path / "rain_timing_readback.py",
                    "--check", rain_path / "rain-timing-results.json"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-B", "research/paper/module-attribution/run.py", "verify"],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    print("Matched the three-arm original H3 VAE and rank-three wet-road readback.", flush=True)
    recheck = Path("research/followup-papers")
    subprocess.run([sys.executable, "-B", recheck / "recheck-paint/verify.py"], cwd=ROOT, check=True)
    for command, message in (
        (["recheck-scene/run.py", "verify"], "Matched the frozen first-pass rain output."),
        (["recheck-scene/run.py", "matched-verify"], "Matched the normalization-control rain output."),
        (["recheck-badge/run.py", "verify"], "Matched the three-arm actual badge output."),
        (["recheck-cost/readback.py", "--check"], "Matched the actual historical ModelArts metering records."),
    ):
        script, *arguments = command
        subprocess.run([sys.executable, "-B", recheck / script, *arguments],
                       cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        print(message, flush=True)
    if args.cfv_source is not None:
        with TemporaryDirectory(prefix="automotive-ad-cfv-") as temporary:
            prepared = Path(temporary) / "audit-inputs"
            subprocess.run(
                [sys.executable, "-B", structure_path / "prepare_cfv.py",
                 args.cfv_source, prepared],
                cwd=ROOT, check=True, stdout=subprocess.DEVNULL,
            )
            subprocess.run(
                [sys.executable, "-B", "research/followup-structure/closure/model_photo_audit.py",
                 "--assets", prepared, "--check"],
                cwd=ROOT, check=True, stdout=subprocess.DEVNULL,
            )
        print("Matched the pinned CFV photo audit from 35 source photos and the released mattes.", flush=True)


if __name__ == "__main__":
    main()

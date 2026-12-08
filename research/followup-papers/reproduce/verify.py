"""Verify published literature files and run the public readbacks without writing."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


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
    args = parser.parse_args()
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


if __name__ == "__main__":
    main()

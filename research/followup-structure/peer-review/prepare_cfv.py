"""Prepare exact CFV stills and the published audit mattes in a temporary folder."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "cfv-inputs.json"
MATTES = HERE / "cfv-mattes.npz"


def match(pending, data):
    fingerprint = sha256(data).hexdigest()
    if fingerprint in pending:
        pending[fingerprint] = data


def prepare(source, out):
    spec = json.loads(MANIFEST.read_text(encoding="utf-8"))
    wanted = dict.fromkeys(spec["photos"].values())
    if source.is_dir():
        for path in source.rglob("*"):
            if path.suffix.lower() in (".jpg", ".jpeg") and path.is_file():
                match(wanted, path.read_bytes())
    else:
        with ZipFile(source) as archive:
            for item in archive.infolist():
                if Path(item.filename).suffix.lower() in (".jpg", ".jpeg"):
                    match(wanted, archive.read(item))
                if all(data is not None for data in wanted.values()):
                    break
    missing = [name for name, fingerprint in spec["photos"].items() if wanted[fingerprint] is None]
    if missing:
        raise ValueError(f"Missing exact CFV photo bytes from revision {spec['dataset_release']}: {', '.join(missing)}")
    if sha256(MATTES.read_bytes()).hexdigest() != spec["mattes_archive_sha256"]:
        raise ValueError("The published vehicle mattes archive has changed.")
    files = {name: wanted[fingerprint] for name, fingerprint in spec["photos"].items()}
    with np.load(MATTES, allow_pickle=False) as mattes:
        for name, fingerprint in spec["mattes"].items():
            data = mattes[name.removesuffix(".png")].tobytes()
            if sha256(data).hexdigest() != fingerprint:
                raise ValueError(f"Published matte mismatch: {name}")
            files[name] = data
    out.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    print(f"Prepared and verified {len(spec['photos'])} exact source photos and mattes in {out}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="pinned dataset test.zip, or a directory with the original JPEGs")
    parser.add_argument("output", type=Path, help="a new directory for the selected photos and masks")
    args = parser.parse_args()
    prepare(args.source, args.output)

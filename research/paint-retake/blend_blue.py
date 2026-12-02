"""Combine two same-master blue latent references and retest the original VAE."""

from pathlib import Path

from retake import digest, dump, latent_regions, mask_data, projection, read_latent, save_latent, vae_job, weight_guard

ROOT = Path(".runtime/paint-retake")
MASKS = Path(".runtime/fresh100/paint-retake")


def main():
    work = ROOT/"blue-mixed"
    work.mkdir(parents=True,exist_ok=True)
    root = ROOT/"tight"
    salt = ROOT/"cobalt/blue-cobalt/code.latent"
    common = root/"neutral/code.latent"
    coat = root/"blue-coat/code.latent"
    base = read_latent(common)
    donor = .55*read_latent(coat)+.45*read_latent(salt)
    geometry = mask_data(MASKS/"parts-masks.npz", MASKS/"edge-masks.npz")
    region, guard = latent_regions(geometry)
    equivalent, weight = weight_guard(base+region*(donor-base),base,guard,projection(root))
    edited = work/"edited.latent"
    save_latent(edited,equivalent)
    _, receipt = vae_job("decode",edited,work,3)
    dump(work/"lineage.json",{"input_reference_latent_sha256":[digest(coat),digest(salt)],
        "weights":[.55,.45],"weight_adjustment":weight,"decode":receipt})


if __name__ == "__main__":
    main()

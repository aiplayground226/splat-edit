#!/usr/bin/env python3
"""Build the floater-cleanup test sample: the CC0 potted plant plus synthetic floaters.

Copies samples/dxgl_potted_plant.ply and appends about 400 synthetic "floater"
splats: small, semi-transparent stray Gaussians scattered in a shell around the
plant, plus a few small tight clusters. The floaters are synthetic (not from a
real capture); they exist to show what the editor's floater cleanup removes.

Seeded, so the output is reproducible. The original plant splats are kept
bit-exact and come first in the file, so the appended splats (indices >= the
original count) are exactly the synthetic floaters.

Usage (from the project folder):
  python tools/make_floater_sample.py [--input samples/dxgl_potted_plant.ply] \
      [--output samples/dxgl_potted_plant_with_floaters.ply] [--seed 298] [--scattered 320] [--clusters 4]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from splat_edit.plyio import load_ply, save_ply, make_cloud_like, concat_clouds, SH_C0  # noqa: E402


def shell_points(rng, center, radii, n, rmin, rmax, zlo, zhi):
    """Uniform points in an ellipsoidal shell around the plant, above the ground."""
    out = []
    while len(out) < n:
        d = rng.normal(size=(n * 3, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        t = rng.uniform(rmin ** 3, rmax ** 3, size=n * 3) ** (1 / 3)
        p = center + d * t[:, None] * radii
        p = p[(p[:, 2] >= zlo) & (p[:, 2] <= zhi)]
        out.extend(p.tolist())
    return np.array(out[:n])


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", default=os.path.join(here, "..", "samples", "dxgl_potted_plant.ply"))
    ap.add_argument("--output", default=os.path.join(here, "..", "samples", "dxgl_potted_plant_with_floaters.ply"))
    ap.add_argument("--seed", type=int, default=298)
    ap.add_argument("--scattered", type=int, default=320, help="isolated floaters in the shell")
    ap.add_argument("--clusters", type=int, default=4, help="number of floater clusters")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    plant = load_ply(a.input)
    x = plant.xyz
    lo, hi = np.percentile(x, 1, axis=0), np.percentile(x, 99, axis=0)
    center = (lo + hi) / 2
    radii = (hi - lo) / 2
    ground = float(x[:, 2].min())
    zlo, zhi = ground + 0.03 * (hi[2] - lo[2]), float(x[:, 2].max()) + 0.25 * radii[2]

    # Isolated floaters: shell from 1.2x to 1.9x the plant's extent.
    P = [shell_points(rng, center, radii, a.scattered, 1.2, 1.9, zlo, zhi)]
    kind = [np.zeros(a.scattered, int)]
    # Clusters: a few tight groups of 15-25 floaters each, in the same shell.
    sizes = rng.integers(15, 26, size=a.clusters)
    centres = shell_points(rng, center, radii, a.clusters, 1.3, 1.8, zlo + 0.05 * radii[2], zhi)
    for c, k in zip(centres, sizes):
        P.append(c + rng.normal(scale=0.035 * radii.mean(), size=(int(k), 3)))
        kind.append(np.ones(int(k), int))
    P = np.concatenate(P)
    kind = np.concatenate(kind)
    n = len(P)

    fl = make_cloud_like(plant, n)
    fl.xyz = P
    med = float(np.median(plant.scales.max(1)))
    s = med * rng.uniform(0.35, 0.9, size=(n, 1)) * rng.uniform(0.7, 1.3, size=(n, 3))
    fl.scales = s
    q = rng.normal(size=(n, 4))
    fl.quats = q
    # Semi-transparent: opacity 0.12 to 0.45, above the cleanup's low-opacity cutoff (0.02),
    # so they are removed for being stray, not for being invisible.
    fl.opacity = rng.uniform(0.12, 0.45, size=n)
    # Muted, washed-out colours typical of floaters (greys, dull greens/browns).
    base = rng.uniform(0.35, 0.8, size=(n, 1))
    rgb = np.clip(base + rng.normal(scale=0.08, size=(n, 3)), 0.05, 0.95)
    fl.f_dc = (rgb - 0.5) / SH_C0
    if fl.rest_names:
        fl.set_cols(fl.rest_names, np.zeros((n, len(fl.rest_names))))

    out = plant.copy()
    out.data = concat_clouds([plant, fl])
    out.comments = list(plant.comments) + [
        f"Derived from dxgl_potted_plant.ply (CC0) with {n} synthetic floaters added"
        f" ({a.scattered} scattered, {int(sizes.sum())} in {a.clusters} clusters), seed {a.seed},"
        " by tools/make_floater_sample.py"]
    save_ply(out, a.output)
    print(f"wrote {a.output}: {plant.n} original + {n} synthetic floaters "
          f"({a.scattered} scattered + {int(sizes.sum())} in {a.clusters} clusters) = {out.n}")


if __name__ == "__main__":
    main()

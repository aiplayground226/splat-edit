# Sample files and licences

| File | Source | Licence | Notes |
|---|---|---|---|
| `dxgl_potted_plant.ply` | "potted plant" Gaussian splat, from the public sample set used for splat tooling tests (Nerstudio export) | CC0 | Real photo-trained splat, 51,278 splats, z up. |
| `street_corner_synthetic.ply` | Built with `tools/make_street_sample.py` from the Poly Haven models **street_lamp_01** and **modular_street_seating** (https://polyhaven.com), whose meshes and textures are CC0 | CC0 (source assets) | **Synthetic**: mesh surfaces sampled into small flat Gaussians coloured from the diffuse textures (414k splats, z up, SH degree 0). Not a photo-trained capture. Made to test scene-aware snow on a thin lamp post, bench and pavement. |
| `dxgl_potted_plant_with_floaters.ply` | Derived from `dxgl_potted_plant.ply` with `tools/make_floater_sample.py` | CC0 (derived from the CC0 sample) | **Synthetic floaters added**: the unchanged CC0 potted plant (51,278 splats, kept first in the file) plus 410 synthetic floater splats (320 small, semi-transparent strays scattered in a shell around the plant, and 90 in 4 small clusters), seed 298, reproducible. The floaters are synthetic, not from a real capture. Made to test floater cleanup. |

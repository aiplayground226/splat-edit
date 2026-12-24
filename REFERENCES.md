# References and credits

## Inspiration only (no code copied)

| Project | Licence | Link |
|---|---|---|
| SuperSplat (PlayCanvas) | MIT | https://github.com/playcanvas/supersplat |
| splat-transform (PlayCanvas) | MIT | https://github.com/playcanvas/splat-transform |
| gsplat (nerfstudio-project) | Apache-2.0 | https://github.com/nerfstudio-project/gsplat |

These projects inspired the idea and the feature set. No code was copied from them. gsplat is also an optional CUDA preview backend, used only if the user installs it separately.

## Sample files

| File | Source | Licence | Notes |
|---|---|---|---|
| `samples/dxgl_potted_plant.ply` | "potted plant" Gaussian splat from the public DX.GL sample set used for splat tooling tests (Nerstudio export); asset from Poly Haven | CC0 | Real photo-trained splat, 51,278 splats, z up. |
| `samples/street_corner_synthetic.ply` | Built with `tools/make_street_sample.py` from the Poly Haven models **street_lamp_01** and **modular_street_seating** (https://polyhaven.com), whose meshes and textures are CC0 | CC0 (source assets) | Synthetic: mesh surfaces sampled into small flat Gaussians coloured from the diffuse textures (414k splats, z up, SH degree 0). Not a photo-trained capture. Made to test scene-aware snow on a thin lamp post, bench and pavement. |

Source: `samples/LICENSES.md`.

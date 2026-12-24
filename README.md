# splat-edit

A local editor for 3D Gaussian splat `.ply` files. It runs on your own computer, on the CPU by default, and can use the gsplat CUDA rasteriser for previews if you have it installed.

by Ben Hayward / AI Playground LLC, assisted by Grok

- Website: https://aiplayground.spot
- Public releases: https://aiplayground.spot/public-releases

## What it does

- **Selections**: pick Gaussians by box, sphere, plane, height band, colour or hue, opacity, facing direction or connected cluster, and combine them with `and`, `or` and `not`.
- **Cleanup**: remove floaters, statistical outliers, nearly invisible splats, oversized blobs and (optionally) small detached clusters.
- **Recolour**: tint or match a selection toward a colour while keeping the shading, shift hue, saturation and brightness, and change opacity, including fading along an axis.
- **Edit**: delete or keep a selection, move, rotate, scale or duplicate it, and merge another splat file.
- **Snow**: scene-aware snow added as new splats with real depth on upward-facing, sky-exposed surfaces. Heavy snow also whitens vegetation.
- **Clouds**: volumetric clouds in a band above the scene.
- **Fog**: a ground-hugging volume of faint Gaussians. The default density is **0.10**.
- **Recipes**: a JSON file that lists edit steps and runs them in order, with validation before anything runs.
- **Safety checks**: after an edit, the original splats are compared with the same splats in the result to flag shape drift, such as a thin pole turning into a blob. Added snow, clouds and fog are reported separately.
- **Preview renders**: before/after PNGs from an orbit camera. Use **auto-frame** (`--auto-frame`, `--frame auto`, or `"frame": "auto"` in a recipe) to fit the whole edited scene, including added clouds and fog, without cropping them.

## Install

Needs Python 3.10 or newer. No GPU is required.

```bash
git clone https://github.com/aiplayground226/splat-edit.git   # or unpack the release archive
cd splat-edit
python -m venv .venv
. .venv/bin/activate
pip install -e .
splat-edit --help
```

Dependencies: numpy, scipy, plyfile, pillow and numba. pytest is only needed to run the tests (`pip install -e ".[dev]"`).

The optional GPU preview path needs PyTorch with CUDA and gsplat (`pip install -e ".[gsplat]"`). Without them, `--backend auto` falls back to the CPU renderer. All editing works the same either way, because only previews use a renderer.

## Quick start: command line

```bash
# Inspect a scene: splat count, bounds, up axis, opacity stats
splat-edit info samples/dxgl_potted_plant.ply

# List every recipe step and selection type as JSON
splat-edit commands

# Count what a selection matches (and optionally save just those splats)
splat-edit select samples/dxgl_potted_plant.ply --select '{"type":"height","min":0.5,"relative":true}'

# Clean up floaters and outliers
splat-edit clean samples/dxgl_potted_plant.ply -o plant_clean.ply

# Recolour a selection
splat-edit recolor samples/dxgl_potted_plant.ply -o plant_red.ply \
    --select '{"type":"color","rgb":[0.2,0.5,0.2],"tolerance":0.3}' --color 0.8,0.1,0.1

# Add snow, clouds or fog
splat-edit snow samples/street_corner_synthetic.ply -o street_snow.ply --amount 0.6
splat-edit clouds samples/dxgl_potted_plant.ply -o plant_clouds.ply --count 6
splat-edit fog samples/dxgl_potted_plant.ply -o plant_fog.ply --density 0.10

# Render a preview; auto-frame keeps added clouds and fog in view
splat-edit render plant_clouds.ply -o plant_clouds.png --auto-frame

# Compare an original with an edit
splat-edit check samples/dxgl_potted_plant.ply plant_clean.ply
```

Most commands take `--select '<JSON>'` to limit the edit to a selection, and `--up +z|-z|+y|...` to set the up axis. If `--up` is not given, the up axis is read from a PLY header comment when there is one, otherwise it defaults to `+z`.

## Quick start: recipes

A recipe is a JSON file with an input, an output and a list of steps:

```json
{
  "input": "samples/street_corner_synthetic.ply",
  "output": "out/street_winter.ply",
  "up": "+z",
  "seed": 0,
  "steps": [
    {"op": "clean"},
    {"op": "snow", "amount": 0.7},
    {"op": "fog", "density": 0.10},
    {"op": "render", "path": "out/street_winter.png", "frame": "auto"},
    {"op": "check"}
  ]
}
```

Run it with:

```bash
splat-edit apply out/street_winter.json
```

Paths in a recipe are relative to the recipe file. Every run writes a JSON report (by default `<output>.report.json`) with per-step results and the safety checks. Unknown keys are errors, so a typo cannot silently do nothing. Recipe steps: `clean`, `delete`/`select_delete`, `keep`/`select_keep`, `recolor`, `hue_shift`, `transform`, `duplicate`, `merge`, `opacity`, `snow`, `clouds`, `fog`, `save`, `render`, `check`.

## Selections

A selection is a JSON object with a `"type"`:

| Type | Keys |
|---|---|
| `all` | none (or the string `"all"`) |
| `box` | `min`, `max` as [x, y, z] |
| `sphere` | `center` [x, y, z], `radius` |
| `plane` | `point`, `normal`, `side` (`above`, `below`, `band`), `thickness` |
| `height` | `min` and/or `max` along the up axis; `relative: true` makes them fractions from 0 (lowest) to 1 (highest) of the scene height range |
| `color` / `colour` | `rgb` [r, g, b] 0..1 with `tolerance`, or `hue` in degrees with `hue_tolerance`, optionally `saturation`, `value` |
| `opacity` | `min`, `max` in 0..1 |
| `facing` | `direction` (`up`, `down`, `vertical`/`walls`, or a vector), `max_angle`, optional `min_flatness` |
| `cluster` | `seed_point`, `rank` (0 = largest), `min_size`, `max_size`, `radius` |

Combine them with `{"and": [...]}`, `{"or": [...]}`, `{"not": ...}`, or a plain list (treated as `and`).

## Effect options

**Snow** (`snow`): `amount` (0..1, default 0.6), `max_slope_deg` (steepest surface that holds snow), `thickness`, `coverage` (default 1.0), `vegetation` (`auto`, `none` or a selection), `vegetation_cover`, `snow_color`, `density`, `seed`, `select` (limit snow to a region). Existing splats are not moved, scaled or recoloured, except vegetation that heavy snow buries or dusts.

**Clouds** (`clouds`): `count` (default 6), `altitude` (fraction of scene size above the scene, default 0.35), `spread` (default 1.6), `size` (default 0.22), `density` (default 0.35), `puffs` per cloud (default 60), `color`, `seed`.

**Fog** (`fog`): `density` (**default 0.10**, range (0, 1]), `height` (fog layer height as a fraction of scene size, default 0.5), `extent`, `spacing`, `ground_hugging` (default true), `color`, `seed`.

**Render** (`render`): `azimuth`, `elevation`, `width`, `height`, `background`, `backend` (`auto`, `cpu`, `gsplat`), `distance_scale`, `fov`, and `frame`: `input` (recipe default: fit the original scene so before/after images line up), `current`, or `auto` (fit the edited scene including added clouds and fog, ignoring far outliers). On the command line the default is `current`; add `--auto-frame` or `--frame auto` for auto-frame, or `--frame-like original.ply` to match the original's framing.

## Demo

The `demo/` folder holds release renders made with the recipes in `demo/recipes/`, run from the project folder:

```bash
splat-edit apply demo/recipes/snow_plant_0.4.json
splat-edit apply demo/recipes/clouds_street.json
```

![Before and after for each effect](demo/before_after.png)

| Recipe | Output | What it shows |
|---|---|---|
| [demo/recipes/plant_before.json](demo/recipes/plant_before.json) | [demo/work/before_plant.png](demo/work/before_plant.png) | The potted plant before editing |
| [demo/recipes/street_before.json](demo/recipes/street_before.json) | [demo/work/before_street.png](demo/work/before_street.png) | The street corner (synthetic test scene) before editing |
| [demo/recipes/snow_plant_0.4.json](demo/recipes/snow_plant_0.4.json) | [demo/snow_plant_0.4.png](demo/snow_plant_0.4.png) | Snow on the potted plant, amount 0.4 |
| [demo/recipes/snow_plant_0.9.json](demo/recipes/snow_plant_0.9.json) | [demo/snow_plant_0.9.png](demo/snow_plant_0.9.png) | Snow on the potted plant, amount 0.9 |
| [demo/recipes/snow_street_0.4.json](demo/recipes/snow_street_0.4.json) | [demo/snow_street_0.4.png](demo/snow_street_0.4.png) | Snow on the street corner (synthetic test scene), amount 0.4 |
| [demo/recipes/snow_street_0.9.json](demo/recipes/snow_street_0.9.json) | [demo/snow_street_0.9.png](demo/snow_street_0.9.png) | Snow on the street corner (synthetic test scene), amount 0.9 |
| [demo/recipes/clouds_street.json](demo/recipes/clouds_street.json) | [demo/clouds_street.png](demo/clouds_street.png) | Clouds over the street corner, rendered with auto-frame |
| [demo/recipes/fog_street.json](demo/recipes/fog_street.json) | [demo/fog_street.png](demo/fog_street.png) | Fog on the street corner at the default density (0.10) |
| [demo/recipes/recolor_plant.json](demo/recipes/recolor_plant.json) | [demo/recolor_plant.png](demo/recolor_plant.png) | Leaves selected by hue and height, recoloured autumn orange |
| [demo/recipes/cleanup_plant.json](demo/recipes/cleanup_plant.json) | [demo/cleanup_plant.png](demo/cleanup_plant.png) | Floater cleanup on the potted plant with synthetic floaters added, before and after (with a 2x zoom) |

[demo/before_after.png](demo/before_after.png) puts the before and after of every effect side by side. `demo/make_demo.sh` reruns all the recipes and `demo/compose_demo.py` rebuilds `cleanup_plant.png` and `before_after.png`. Each recipe writes its report to `demo/reports/`. The street corner is a **synthetic test scene**, not a photo-trained capture.

## Samples

- `samples/dxgl_potted_plant.ply`: a real photo-trained potted plant splat (CC0).
- `samples/street_corner_synthetic.ply`: a **synthetic** street corner built from CC0 Poly Haven meshes, made to test snow on thin parts. It is not a photo-trained capture.
- `samples/dxgl_potted_plant_with_floaters.ply`: the CC0 potted plant with 410 **synthetic floaters added** by `tools/make_floater_sample.py` (seeded and reproducible), used by the cleanup demo.

See `samples/LICENSES.md`.

## Limitations

- Only the standard 3D Gaussian Splatting PLY layout is supported (x, y, z, f_dc_*, opacity, scale_*, rot_*). Compressed splat formats, `.splat`, `.spz`, `.ksplat` and other variants are not read.
- Everything runs on the CPU. Large scenes (millions of splats) work but are slower, especially cluster selections, cleanup and CPU preview renders.
- Snow, clouds and fog add new splats. They are approximations built from heuristics (surface facing, sky exposure, colour for vegetation), not physics, so results vary between scenes and are worth checking in a preview.
- Vegetation detection for snow relies on green colour, so non-green plants may not be treated as vegetation unless you pass a selection.
- The facing selection uses each Gaussian's shortest axis as its normal, so it is only meaningful for flat splats.
- The shape check compares original splats by tracking their order through the edit. Comparing two separate files with different splat counts can only give a global comparison.
- The CPU preview renderer is meant for comparisons, not final-quality images.
- There is no graphical interface; it is a command-line and recipe tool.

## Licence

MIT. See [LICENSE](LICENSE). Inspiration and sample credits are in [REFERENCES.md](REFERENCES.md).

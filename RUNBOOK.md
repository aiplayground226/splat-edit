# splat-edit runbook

Exact commands for the common edits. Run them from the project folder after `pip install -e .`. If the package is not installed, put `PYTHONPATH=. .venv/bin/python -m splat_edit` in place of `splat-edit`. Outputs go to `out/`; create it first with `mkdir -p out`.

## 1. Inspect

```bash
splat-edit info samples/dxgl_potted_plant.ply
splat-edit commands          # all recipe steps and selection types
```

## 2. Try a selection before editing

```bash
splat-edit select samples/dxgl_potted_plant.ply --select '{"type":"height","min":0.5,"relative":true}'
splat-edit select samples/dxgl_potted_plant.ply --select '{"type":"height","min":0.2,"max":0.8,"relative":true}' --output out/plant_band.ply
```

## 3. Clean up floaters and outliers

```bash
splat-edit clean samples/dxgl_potted_plant.ply -o out/plant_clean.ply
splat-edit check samples/dxgl_potted_plant.ply out/plant_clean.ply
```

Note: when cleanup removes splats, the two files have different splat counts, so the standalone `check` command prints a warning and exits with code 1. For a full shape check that tracks which splats were removed, add a `{"op": "check"}` step to a recipe instead (see section 10).

## 4. Recolour a selection

```bash
splat-edit recolor samples/dxgl_potted_plant.ply -o out/plant_recolor.ply \
    --select '{"type":"color","rgb":[0.2,0.5,0.2],"tolerance":0.3}' --color 0.8,0.1,0.1 --strength 0.8
splat-edit hue-shift samples/dxgl_potted_plant.ply -o out/plant_hue.ply --degrees 40
```

## 5. Delete or keep a region

```bash
splat-edit delete samples/street_corner_synthetic.ply -o out/street_cut.ply --select '{"type":"box","min":[-100,-100,-100],"max":[0,100,100]}'
splat-edit keep samples/street_corner_synthetic.ply -o out/street_cluster.ply --select '{"type":"cluster","rank":0}'
```

## 6. Snow

```bash
splat-edit snow samples/dxgl_potted_plant.ply -o out/plant_snow_0.4.ply --amount 0.4
splat-edit snow samples/street_corner_synthetic.ply -o out/street_snow_0.9.ply --amount 0.9
```

## 7. Clouds, with auto-frame so they stay in view

```bash
splat-edit clouds samples/dxgl_potted_plant.ply -o out/plant_clouds.ply --count 6
splat-edit render out/plant_clouds.ply -o out/plant_clouds.png --auto-frame
```

## 8. Fog (default density 0.10)

```bash
splat-edit fog samples/dxgl_potted_plant.ply -o out/plant_fog.ply
splat-edit render out/plant_fog.ply -o out/plant_fog.png --frame-like samples/dxgl_potted_plant.ply
```

## 9. Before/after previews

```bash
splat-edit render samples/dxgl_potted_plant.ply -o out/plant_before.png
splat-edit render out/plant_snow_0.4.ply -o out/plant_after.png --frame-like samples/dxgl_potted_plant.ply
```

## 10. Recipe: clean, snow, fog, auto-framed preview, check

```bash
cat > out/winter.json <<'EOF'
{
  "input": "../samples/street_corner_synthetic.ply",
  "output": "street_winter.ply",
  "up": "+z",
  "seed": 0,
  "steps": [
    {"op": "clean"},
    {"op": "snow", "amount": 0.7},
    {"op": "fog", "density": 0.10},
    {"op": "render", "path": "street_winter.png", "frame": "auto"},
    {"op": "check"}
  ]
}
EOF
splat-edit apply out/winter.json
```

The report is written to `out/street_winter.ply.report.json`.

## 11. Tests

```bash
pip install pytest
PYTHONPATH=. python -m pytest -q tests
```

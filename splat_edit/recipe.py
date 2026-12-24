"""JSON edit recipes: a list of steps, each doing one clear thing.

Recipe format:
{
  "input": "scene.ply",
  "output": "scene_edited.ply",
  "up": "+z",                 # optional; default read from PLY comment or +z
  "seed": 0,                  # optional
  "steps": [
    {"op": "clean"},
    {"op": "snow", "amount": 0.8},
    {"op": "save", "path": "copy.ply"}
  ]
}

Every step is validated before anything runs. Unknown keys are errors, so a
typo cannot silently do nothing.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from . import ops
from .checks import shape_check, thin_parts_check
from .effects import effect_clouds, effect_fog, effect_snow
from .geometry import up_from_comments
from .plyio import load_ply, save_ply
from .selection import evaluate_selection

# name -> (allowed keys, required keys, one-line description)
STEP_SPECS = {
    "select_delete": ({"select"}, {"select"}, "Delete the selected Gaussians."),
    "select_keep": ({"select"}, {"select"}, "Keep only the selected Gaussians."),
    "delete": ({"select"}, {"select"}, "Delete the selected Gaussians."),
    "keep": ({"select"}, {"select"}, "Keep only the selected Gaussians."),
    "recolor": ({"select", "color", "strength", "mode"}, {"color"},
                "Recolour selection toward 'color' [r,g,b] 0..1, preserving shading. mode: tint|match."),
    "hue_shift": ({"select", "degrees", "saturation", "brightness"}, set(),
                  "Shift hue (degrees) and optionally scale saturation/brightness of the selection."),
    "transform": ({"select", "translate", "rotate_axis", "rotate_degrees", "scale", "pivot"}, set(),
                  "Move, rotate or scale the selection."),
    "duplicate": ({"select", "translate", "rotate_axis", "rotate_degrees", "scale", "pivot"}, {"select"},
                  "Copy the selection and transform the copy."),
    "merge": ({"other_path", "translate", "rotate_axis", "rotate_degrees", "scale"}, {"other_path"},
              "Append another 3DGS PLY."),
    "opacity": ({"select", "multiply", "set", "fade_to", "fade_axis"}, set(),
                "Change opacity of the selection (multiply, set, or fade_to along an axis)."),
    "clean": ({"select", "min_opacity", "outlier_neighbors", "outlier_std", "outlier_percentile",
               "max_scale_factor", "remove_small_clusters", "cluster_max_size", "cluster_radius",
               "remove_floaters"}, set(),
              "Remove floaters and outliers (low opacity, isolated splats, oversized blobs)."),
    "snow": ({"select", "amount", "max_slope_deg", "thickness", "coverage", "vegetation",
              "vegetation_cover", "seed", "snow_color", "density"}, set(),
             "Add snow on upward-facing, sky-exposed surfaces; heavy snow covers vegetation."),
    "clouds": ({"count", "altitude", "spread", "size", "density", "seed", "color", "puffs"}, set(),
               "Add volumetric clouds above the scene."),
    "fog": ({"density", "height", "extent", "seed", "color", "spacing", "ground_hugging"}, set(),
            "Add fog as a volume of faint Gaussians."),
    "save": ({"path"}, {"path"}, "Save the current state to a PLY (intermediate output)."),
    "render": ({"path", "azimuth", "elevation", "width", "height", "background", "backend",
                "distance_scale", "frame", "fov"}, {"path"},
               "Render a preview PNG of the current state. frame: input (default, fit the original scene) | current | auto (fit the edited scene incl. added clouds/fog, ignoring far outliers)."),
    "check": ({"path"}, set(), "Run the shape check against the original input and save a JSON report."),
}


class RecipeError(ValueError):
    pass


def _resolve(base, p):
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))


def validate_recipe(recipe: dict):
    if not isinstance(recipe, dict):
        raise RecipeError("recipe must be a JSON object")
    for k in recipe:
        if k not in ("input", "output", "up", "seed", "steps", "check_shapes", "description"):
            raise RecipeError(f"unknown recipe key {k!r}")
    if "input" not in recipe:
        raise RecipeError("recipe needs 'input'")
    steps = recipe.get("steps")
    if not isinstance(steps, list) or not steps:
        raise RecipeError("recipe needs a non-empty 'steps' list")
    if "output" not in recipe and not any(isinstance(s, dict) and s.get("op") == "save" for s in steps):
        raise RecipeError("recipe needs 'output' (or a 'save' step)")
    up = recipe.get("up")
    if up is not None and up not in ("+z", "-z", "+y", "-y", "+x", "-x"):
        raise RecipeError("'up' must be one of +z -z +y -y +x -x")
    for i, st in enumerate(steps):
        if not isinstance(st, dict) or "op" not in st:
            raise RecipeError(f"step {i}: must be an object with 'op'")
        op = st["op"]
        if op not in STEP_SPECS:
            raise RecipeError(f"step {i}: unknown op {op!r}; valid: {sorted(STEP_SPECS)}")
        allowed, required, _ = STEP_SPECS[op]
        keys = set(st) - {"op", "note"}
        extra = keys - allowed
        if extra:
            raise RecipeError(f"step {i} ({op}): unknown keys {sorted(extra)}; allowed: {sorted(allowed)}")
        missing = required - keys
        if missing:
            raise RecipeError(f"step {i} ({op}): missing {sorted(missing)}")
        if op == "opacity" and sum(k in st for k in ("multiply", "set", "fade_to")) != 1:
            raise RecipeError(f"step {i} (opacity): give exactly one of 'multiply', 'set', 'fade_to'")
        if op == "render" and "frame" in st and st["frame"] not in ("input", "current", "auto"):
            raise RecipeError(f"step {i} (render): 'frame' must be 'input', 'current' or 'auto'")
        if "vegetation" in st and not isinstance(st["vegetation"], (str, dict, list)):
            raise RecipeError(f"step {i}: 'vegetation' must be 'auto', 'none' or a selection")
    return True


def load_recipe(path: str) -> dict:
    with open(path) as f:
        try:
            r = json.load(f)
        except json.JSONDecodeError as e:
            raise RecipeError(f"{path}: invalid JSON: {e}")
    validate_recipe(r)
    return r


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items() if k != "source_index"}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def run_recipe(recipe: dict, base_dir: str = ".", log=print) -> dict:
    """Run a validated recipe. Returns a report dict (also written next to the output)."""
    from .render import orbit_camera, render, save_png

    validate_recipe(recipe)
    t0 = time.time()
    in_path = _resolve(base_dir, recipe["input"])
    original = load_ply(in_path)
    cloud = original.copy()
    up = recipe.get("up") or up_from_comments(original.comments) or "+z"
    seed = int(recipe.get("seed", 0))
    prov = np.arange(cloud.n, dtype=np.int64)
    report = {"input": in_path, "up": up, "input_splats": original.n, "steps": []}
    outputs = []

    def track(info):
        nonlocal prov
        si = info.get("source_index")
        if si is not None:
            si = np.asarray(si)
            newp = np.full(len(si), -1, dtype=np.int64)
            m = si >= 0
            newp[m] = prov[si[m]]
            prov = newp

    for i, st in enumerate(recipe["steps"]):
        op = st["op"]
        args = {k: v for k, v in st.items() if k not in ("op", "note", "select")}
        sel = st.get("select")
        mask = evaluate_selection(cloud, sel, up) if sel is not None else np.ones(cloud.n, bool)
        info = {"selected": int(mask.sum())} if sel is not None else {}
        before_n = cloud.n
        try:
            if op in ("delete", "select_delete"):
                cloud, r = ops.op_delete(cloud, mask); track(r); info.update(r)
            elif op in ("keep", "select_keep"):
                cloud, r = ops.op_keep(cloud, mask); track(r); info.update(r)
            elif op == "recolor":
                cloud, r = ops.op_recolor(cloud, mask, **args); info.update(r)
            elif op == "hue_shift":
                cloud, r = ops.op_hue_shift(cloud, mask, **args); info.update(r)
            elif op == "transform":
                cloud, r = ops.op_transform(cloud, mask, **args); info.update(r)
            elif op == "duplicate":
                cloud, r = ops.op_duplicate(cloud, mask, **args); track(r); info.update(r)
            elif op == "merge":
                a = dict(args); a["other_path"] = _resolve(base_dir, a["other_path"])
                cloud, r = ops.op_merge(cloud, **a); track(r); info.update(r)
            elif op == "opacity":
                cloud, r = ops.op_opacity(cloud, mask, up=up, **args); info.update(r)
            elif op == "clean":
                cloud, r = ops.op_clean(cloud, mask if sel is not None else None, **args); track(r); info.update(r)
            elif op == "snow":
                a = dict(args); a.setdefault("seed", seed)
                veg = a.get("vegetation", "auto")
                if isinstance(veg, (dict, list)):
                    a["vegetation"] = evaluate_selection(cloud, veg, up)
                region = mask if sel is not None else None
                cloud, r = effect_snow(cloud, up=up, region=region, **a); track(r); info.update(r)
            elif op == "clouds":
                a = dict(args); a.setdefault("seed", seed)
                cloud, r = effect_clouds(cloud, up=up, **a); track(r); info.update(r)
            elif op == "fog":
                a = dict(args); a.setdefault("seed", seed)
                cloud, r = effect_fog(cloud, up=up, **a); track(r); info.update(r)
            elif op == "save":
                p = _resolve(base_dir, st["path"]); save_ply(cloud, p); outputs.append(p); info["saved"] = p
            elif op == "render":
                a = dict(args)
                p = _resolve(base_dir, a.pop("path"))
                frame_mode = a.pop("frame", "input")
                if frame_mode not in ("input", "current", "auto"):
                    raise ValueError("'frame' must be 'input', 'current' or 'auto'")
                frame = original if frame_mode == "input" else cloud
                cam = orbit_camera(cloud, float(a.pop("azimuth", 35.0)), float(a.pop("elevation", 18.0)), up,
                                   int(a.pop("width", 960)), int(a.pop("height", 640)),
                                   float(a.pop("fov", 50.0)), float(a.pop("distance_scale", 1.0)),
                                   frame_cloud=frame, auto_frame=(frame_mode == "auto"))
                bg = tuple(a.pop("background", (1.0, 1.0, 1.0)))
                img, used = render(cloud, cam, bg, a.pop("backend", "auto"))
                save_png(img, p); outputs.append(p)
                info.update({"rendered": p, "backend": used, "frame": frame_mode})
            elif op == "check":
                rep = {"shape": shape_check(original, cloud, prov),
                       "thin_parts": thin_parts_check(original, cloud, prov, up=up)}
                info.update(rep)
                if "path" in st:
                    p = _resolve(base_dir, st["path"])
                    with open(p, "w") as f:
                        json.dump(_jsonable(rep), f, indent=2)
                    outputs.append(p)
        except (ValueError, TypeError, FileNotFoundError) as e:
            raise RecipeError(f"step {i} ({op}): {e}")
        info["splats_before"] = before_n
        info["splats_after"] = cloud.n
        report["steps"].append({"step": i, "op": op, **_jsonable(info)})
        log(f"step {i} {op}: {before_n} -> {cloud.n} splats")

    if "output" in recipe:
        out_path = _resolve(base_dir, recipe["output"])
        save_ply(cloud, out_path)
        outputs.append(out_path)
        report["output"] = out_path
    if recipe.get("check_shapes", True):
        report["shape_check"] = _jsonable(shape_check(original, cloud, prov))
        report["thin_parts_check"] = _jsonable(thin_parts_check(original, cloud, prov, up=up))
    report["output_splats"] = cloud.n
    report["outputs"] = outputs
    report["seconds"] = round(time.time() - t0, 2)
    return report

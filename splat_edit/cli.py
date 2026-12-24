"""Command-line interface for splat_edit.

Every command does one thing, prints JSON, and exits non-zero with a clear
error message when arguments are wrong.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import __version__
from . import ops
from .checks import shape_check, thin_parts_check
from .effects import effect_clouds, effect_fog, effect_snow
from .geometry import up_from_comments
from .plyio import load_ply, save_ply
from .recipe import STEP_SPECS, RecipeError, load_recipe, run_recipe
from .selection import evaluate_selection


def _emit(obj):
    print(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def _sel(text):
    if text is None:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"--select must be JSON: {e}")


def _up(cloud, up):
    return up or up_from_comments(cloud.comments) or "+z"


def _mask(cloud, text, up):
    s = _sel(text)
    return evaluate_selection(cloud, s, up) if s is not None else np.ones(cloud.n, bool)


def build_parser():
    p = argparse.ArgumentParser(prog="splat-edit", description="Local, scene-aware 3D Gaussian Splat editor.")
    p.add_argument("--version", action="version", version=f"splat-edit {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("info", help="Print splat count, SH degree, bounds, up axis and opacity stats.")
    s.add_argument("input")

    s = sub.add_parser("commands", help="Print the command/recipe reference as JSON.")

    s = sub.add_parser("apply", help="Run a JSON edit recipe.")
    s.add_argument("recipe")
    s.add_argument("--report", help="Write the JSON report here (default: <output>.report.json)")

    s = sub.add_parser("select", help="Count (and optionally save) the Gaussians matched by a selection.")
    s.add_argument("input")
    s.add_argument("--select", required=True, help="Selection JSON")
    s.add_argument("--up")
    s.add_argument("--output", help="Save only the selected Gaussians to this PLY")

    def io(sp):
        sp.add_argument("input")
        sp.add_argument("--output", "-o", required=True)
        sp.add_argument("--select", help="Selection JSON (default: all)")
        sp.add_argument("--up")

    s = sub.add_parser("delete", help="Delete selected Gaussians."); io(s)
    s = sub.add_parser("keep", help="Keep only selected Gaussians."); io(s)

    s = sub.add_parser("recolor", help="Recolour selection toward a colour, preserving shading."); io(s)
    s.add_argument("--color", required=True, help="r,g,b in 0..1")
    s.add_argument("--strength", type=float, default=1.0)
    s.add_argument("--mode", choices=["tint", "match"], default="tint")

    s = sub.add_parser("hue-shift", help="Shift hue / saturation / brightness of the selection."); io(s)
    s.add_argument("--degrees", type=float, default=0.0)
    s.add_argument("--saturation", type=float, default=1.0)
    s.add_argument("--brightness", type=float, default=1.0)

    for name in ("transform", "duplicate"):
        s = sub.add_parser(name, help=f"{name} the selection."); io(s)
        s.add_argument("--translate", help="x,y,z")
        s.add_argument("--rotate-axis", help="x,y,z")
        s.add_argument("--rotate-degrees", type=float, default=0.0)
        s.add_argument("--scale", default="1.0", help="s or sx,sy,sz")
        s.add_argument("--pivot", help="x,y,z")

    s = sub.add_parser("merge", help="Append another PLY.")
    s.add_argument("input"); s.add_argument("other"); s.add_argument("--output", "-o", required=True)
    s.add_argument("--translate"); s.add_argument("--rotate-axis")
    s.add_argument("--rotate-degrees", type=float, default=0.0); s.add_argument("--scale", default="1.0")

    s = sub.add_parser("opacity", help="Change opacity of the selection."); io(s)
    s.add_argument("--multiply", type=float); s.add_argument("--set", type=float)
    s.add_argument("--fade-to", type=float); s.add_argument("--fade-axis")

    s = sub.add_parser("clean", help="Remove floaters and outliers."); io(s)
    s.add_argument("--min-opacity", type=float, default=0.02)
    s.add_argument("--outlier-percentile", type=float, default=99.7)
    s.add_argument("--max-scale-factor", type=float, default=0.0)
    s.add_argument("--remove-small-clusters", action="store_true")
    s.add_argument("--cluster-max-size", type=int, default=30)

    s = sub.add_parser("snow", help="Add scene-aware snow."); io(s)
    s.add_argument("--amount", type=float, default=0.6)
    s.add_argument("--max-slope-deg", type=float, default=50.0)
    s.add_argument("--thickness", type=float)
    s.add_argument("--coverage", type=float, default=1.0)
    s.add_argument("--vegetation", default="auto", help="'auto', 'none' or selection JSON")
    s.add_argument("--seed", type=int, default=0)

    s = sub.add_parser("clouds", help="Add volumetric clouds.")
    s.add_argument("input"); s.add_argument("--output", "-o", required=True); s.add_argument("--up")
    s.add_argument("--count", type=int, default=6); s.add_argument("--altitude", type=float, default=0.35)
    s.add_argument("--density", type=float, default=0.35); s.add_argument("--seed", type=int, default=0)

    s = sub.add_parser("fog", help="Add volumetric fog.")
    s.add_argument("input"); s.add_argument("--output", "-o", required=True); s.add_argument("--up")
    s.add_argument("--density", type=float, default=0.10); s.add_argument("--height", type=float, default=0.5)
    s.add_argument("--seed", type=int, default=0)

    s = sub.add_parser("render", help="Render a preview PNG.")
    s.add_argument("input"); s.add_argument("--output", "-o", required=True); s.add_argument("--up")
    s.add_argument("--azimuth", type=float, default=35.0); s.add_argument("--elevation", type=float, default=18.0)
    s.add_argument("--width", type=int, default=960); s.add_argument("--height", type=int, default=640)
    s.add_argument("--background", default="1,1,1"); s.add_argument("--backend", default="auto", choices=["auto", "cpu", "gsplat"])
    s.add_argument("--distance-scale", type=float, default=1.0)
    s.add_argument("--frame-like", help="Fit the camera to this PLY instead (use the original for before/after pairs)")
    s.add_argument("--frame", choices=["current", "auto"], default="current",
                   help="auto: fit the whole edited scene including added clouds/fog, ignoring far outliers")
    s.add_argument("--auto-frame", action="store_true", help="Same as --frame auto")

    s = sub.add_parser("check", help="Shape check between an original and an edited PLY (same splat order assumed unless provenance is known).")
    s.add_argument("before"); s.add_argument("after"); s.add_argument("--up")
    return p


def _floats(text, n=None):
    if text is None:
        return None
    v = [float(t) for t in str(text).split(",")]
    if n is not None and len(v) != n:
        raise ValueError(f"expected {n} comma-separated numbers, got {text!r}")
    return v


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except (ValueError, RecipeError, FileNotFoundError, KeyError) as e:
        print(json.dumps({"ok": False, "error": str(e)}), file=sys.stderr)
        return 2


def _run(args):
    cmd = args.cmd
    if cmd == "commands":
        from .selection import SELECTORS
        _emit({
            "recipe_steps": {k: {"allowed": sorted(v[0]), "required": sorted(v[1]), "does": v[2]} for k, v in STEP_SPECS.items()},
            "selection_types": sorted(set(SELECTORS)) + ["and", "or", "not"],
        })
        return 0
    if cmd == "apply":
        import os
        recipe = load_recipe(args.recipe)
        base = os.path.dirname(os.path.abspath(args.recipe))
        rep = run_recipe(recipe, base, log=lambda m: print(m, file=sys.stderr))
        rp = args.report or (rep.get("output", os.path.join(base, "recipe")) + ".report.json")
        with open(rp, "w") as f:
            json.dump(rep, f, indent=2)
        rep["report_path"] = rp
        _emit({k: v for k, v in rep.items() if k not in ("steps",)} | {"steps": [
            {kk: vv for kk, vv in s.items() if kk not in ("shape", "thin_parts")} for s in rep["steps"]]})
        return 0
    if cmd == "info":
        c = load_ply(args.input)
        x = c.xyz
        _emit({"file": args.input, "splats": c.n, "sh_degree": c.sh_degree, "properties": len(c.names),
               "up_from_header": up_from_comments(c.comments), "comments": c.comments,
               "bounds_min": np.percentile(x, 0.5, 0).round(5).tolist(),
               "bounds_max": np.percentile(x, 99.5, 0).round(5).tolist(),
               "opacity_percentiles": dict(zip(["p1", "p5", "p50", "p95"], np.percentile(c.opacity, [1, 5, 50, 95]).round(4).tolist()))})
        return 0
    if cmd == "check":
        b, a = load_ply(args.before), load_ply(args.after)
        up = _up(b, args.up)
        if a.n != b.n:
            _emit({"warning": "splat counts differ; without provenance only a global comparison is possible",
                   "before": b.n, "after": a.n})
            return 1
        prov = np.arange(b.n)
        _emit({"shape": shape_check(b, a, prov), "thin_parts": thin_parts_check(b, a, prov, up=up)})
        return 0

    c = load_ply(args.input)
    up = _up(c, getattr(args, "up", None))
    if cmd == "select":
        m = evaluate_selection(c, _sel(args.select), up)
        res = {"selected": int(m.sum()), "total": c.n}
        if args.output:
            save_ply(c.subset(m), args.output); res["output"] = args.output
        _emit(res); return 0
    if cmd == "render":
        from .render import orbit_camera, render, save_png
        auto = args.auto_frame or args.frame == "auto"
        if auto and args.frame_like:
            raise ValueError("use either --frame-like or --auto-frame/--frame auto, not both")
        frame = load_ply(args.frame_like) if args.frame_like else c
        cam = orbit_camera(c, args.azimuth, args.elevation, up, args.width, args.height,
                           distance_scale=args.distance_scale, frame_cloud=frame, auto_frame=auto)
        img, used = render(c, cam, tuple(_floats(args.background, 3)), args.backend)
        save_png(img, args.output)
        _emit({"output": args.output, "backend": used, "frame": "auto" if auto else ("frame-like" if args.frame_like else "current")}); return 0

    mask = _mask(c, getattr(args, "select", None), up) if hasattr(args, "select") else np.ones(c.n, bool)
    prov = None
    if cmd == "delete":
        out, info = ops.op_delete(c, mask)
    elif cmd == "keep":
        out, info = ops.op_keep(c, mask)
    elif cmd == "recolor":
        out, info = ops.op_recolor(c, mask, color=_floats(args.color, 3), strength=args.strength, mode=args.mode)
    elif cmd == "hue-shift":
        out, info = ops.op_hue_shift(c, mask, args.degrees, args.saturation, args.brightness)
    elif cmd in ("transform", "duplicate"):
        sc = _floats(args.scale)
        sc = sc[0] if len(sc) == 1 else sc
        f = ops.op_transform if cmd == "transform" else ops.op_duplicate
        out, info = f(c, mask, _floats(args.translate, 3), _floats(args.rotate_axis, 3), args.rotate_degrees, sc,
                      _floats(args.pivot, 3))
    elif cmd == "merge":
        sc = _floats(args.scale); sc = sc[0] if len(sc) == 1 else sc
        out, info = ops.op_merge(c, args.other, _floats(args.translate, 3), _floats(args.rotate_axis, 3),
                                 args.rotate_degrees, sc)
    elif cmd == "opacity":
        fa = args.fade_axis if args.fade_axis in (None, "up") else _floats(args.fade_axis, 3)
        out, info = ops.op_opacity(c, mask, args.multiply, args.set, args.fade_to, fa, up)
    elif cmd == "clean":
        out, info = ops.op_clean(c, mask if args.select else None, min_opacity=args.min_opacity,
                                 outlier_percentile=args.outlier_percentile, max_scale_factor=args.max_scale_factor,
                                 remove_small_clusters=args.remove_small_clusters, cluster_max_size=args.cluster_max_size)
    elif cmd == "snow":
        veg = args.vegetation
        if veg not in ("auto", "none"):
            veg = evaluate_selection(c, _sel(veg), up)
        out, info = effect_snow(c, amount=args.amount, up=up, max_slope_deg=args.max_slope_deg,
                                thickness=args.thickness, coverage=args.coverage, vegetation=veg,
                                seed=args.seed, region=mask if args.select else None)
    elif cmd == "clouds":
        out, info = effect_clouds(c, count=args.count, up=up, altitude=args.altitude, density=args.density, seed=args.seed)
    elif cmd == "fog":
        out, info = effect_fog(c, density=args.density, up=up, height=args.height, seed=args.seed)
    else:
        raise ValueError(f"unknown command {cmd}")
    prov = info.get("source_index")
    if prov is None:
        prov = np.arange(c.n)
    save_ply(out, args.output)
    rep = {"ok": True, "command": cmd, "output": args.output, "splats_before": c.n, "splats_after": out.n}
    rep.update({k: v for k, v in info.items() if k != "source_index"})
    if len(prov) == out.n:
        rep["shape_check"] = shape_check(c, out, prov)
        rep["thin_parts_check"] = thin_parts_check(c, out, prov, up=up)
    _emit(rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())

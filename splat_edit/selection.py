"""Selection of Gaussians by geometry, colour, opacity, orientation and connectivity.

A selection is a boolean mask of length N. Every selector validates its
arguments and raises ValueError with a clear message on bad input.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .geometry import splat_normals, up_vector


def _vec3(v, name):
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    if a.shape[0] != 3 or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be three finite numbers [x, y, z]")
    return a


def _num(v, name):
    try:
        f = float(v)
    except Exception:
        raise ValueError(f"{name} must be a number")
    if not np.isfinite(f):
        raise ValueError(f"{name} must be finite")
    return f


# ---------------------------------------------------------------- primitives
def select_all(cloud):
    return np.ones(cloud.n, dtype=bool)


def select_box(cloud, min=None, max=None):
    if min is None or max is None:
        raise ValueError("box needs 'min' and 'max' as [x, y, z]")
    lo, hi = _vec3(min, "min"), _vec3(max, "max")
    if np.any(lo > hi):
        raise ValueError("box 'min' must be <= 'max' on every axis")
    x = cloud.xyz
    return np.all((x >= lo) & (x <= hi), axis=1)


def select_sphere(cloud, center=None, radius=None):
    if center is None or radius is None:
        raise ValueError("sphere needs 'center' [x, y, z] and 'radius'")
    c, r = _vec3(center, "center"), _num(radius, "radius")
    if r <= 0:
        raise ValueError("sphere 'radius' must be > 0")
    return np.linalg.norm(cloud.xyz - c, axis=1) <= r


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Vectorised RGB->HSV, h in degrees [0,360), s,v in [0,1]."""
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    mx, mn = rgb.max(1), rgb.min(1)
    d = mx - mn
    h = np.zeros_like(mx)
    nz = d > 1e-12
    ir = nz & (mx == r)
    ig = nz & (mx == g) & ~ir
    ib = nz & ~ir & ~ig
    h[ir] = ((g[ir] - b[ir]) / d[ir]) % 6
    h[ig] = (b[ig] - r[ig]) / d[ig] + 2
    h[ib] = (r[ib] - g[ib]) / d[ib] + 4
    h *= 60.0
    s = np.where(mx > 1e-12, d / np.maximum(mx, 1e-12), 0.0)
    return np.stack([h, s, mx], axis=1)


def select_color(cloud, rgb=None, tolerance=0.2, hue=None, hue_tolerance=20.0,
                 saturation=None, value=None):
    """Colour selection on the base (DC) colour.

    Either 'rgb' [r,g,b] in 0..1 with Euclidean 'tolerance', or 'hue' in degrees
    (wraps around) with 'hue_tolerance'. Optional 'saturation' and 'value' are
    [min, max] ranges in 0..1.
    """
    m = np.ones(cloud.n, dtype=bool)
    c = cloud.rgb
    if rgb is None and hue is None and saturation is None and value is None:
        raise ValueError("color needs at least one of 'rgb', 'hue', 'saturation', 'value'")
    if rgb is not None:
        t = _vec3(rgb, "rgb")
        tol = _num(tolerance, "tolerance")
        if tol <= 0:
            raise ValueError("'tolerance' must be > 0")
        m &= np.linalg.norm(c - t, axis=1) <= tol
    hsv = None
    if hue is not None or saturation is not None or value is not None:
        hsv = rgb_to_hsv(c)
    if hue is not None:
        htol = _num(hue_tolerance, "hue_tolerance")
        if not (0 < htol <= 180):
            raise ValueError("'hue_tolerance' must be in (0, 180]")
        dh = np.abs((hsv[:, 0] - _num(hue, "hue") + 180.0) % 360.0 - 180.0)
        m &= dh <= htol
    for key, rng, col in (("saturation", saturation, 1), ("value", value, 2)):
        if rng is not None:
            a = np.asarray(rng, dtype=np.float64).reshape(-1)
            if a.shape[0] != 2 or a[0] > a[1]:
                raise ValueError(f"'{key}' must be [min, max] with min <= max")
            m &= (hsv[:, col] >= a[0]) & (hsv[:, col] <= a[1])
    return m


def select_opacity(cloud, min=0.0, max=1.0):
    lo, hi = _num(min, "min"), _num(max, "max")
    if not (0 <= lo <= hi <= 1):
        raise ValueError("opacity needs 0 <= min <= max <= 1")
    o = cloud.opacity
    return (o >= lo) & (o <= hi)


def heights(cloud, up="+z"):
    return cloud.xyz @ up_vector(up)


def select_height(cloud, min=None, up="+z", relative=False, max_h=None, **kwargs):
    """Height band along the up axis. With relative=True, min/max are fractions
    (0 = lowest, 1 = highest) of the robust scene height range.

    The upper bound is passed as the recipe key "max". It is stored internally
    as max_h so it does not shadow the built-in max().
    """
    if "max" in kwargs:
        if max_h is not None:
            raise ValueError("height: give 'max' only once")
        max_h = kwargs.pop("max")
    if kwargs:
        raise TypeError(f"unexpected keyword argument(s) {sorted(kwargs)}")
    if min is None and max_h is None:
        raise ValueError("height needs 'min' and/or 'max'")
    h = heights(cloud, up)
    lo = -np.inf if min is None else _num(min, "min")
    hi = np.inf if max_h is None else _num(max_h, "max")
    if relative:
        h0, h1 = np.percentile(h, 0.5), np.percentile(h, 99.5)
        rng = max(h1 - h0, 1e-12)
        h = (h - h0) / rng
    if lo > hi:
        raise ValueError("height 'min' must be <= 'max'")
    return (h >= lo) & (h <= hi)


def select_plane(cloud, point=None, normal=None, side="above", thickness=None):
    """Splats on one side of a plane through 'point' with the given 'normal'.

    side: 'above' (positive normal side), 'below', or 'band' (within +-thickness/2).
    """
    if point is None or normal is None:
        raise ValueError("plane needs 'point' and 'normal'")
    p, n = _vec3(point, "point"), _vec3(normal, "normal")
    if np.linalg.norm(n) < 1e-12:
        raise ValueError("plane 'normal' must be non-zero")
    n = n / np.linalg.norm(n)
    d = (cloud.xyz - p) @ n
    if side == "above":
        return d >= 0
    if side == "below":
        return d < 0
    if side == "band":
        if thickness is None or _num(thickness, "thickness") <= 0:
            raise ValueError("side 'band' needs 'thickness' > 0")
        return np.abs(d) <= _num(thickness, "thickness") / 2
    raise ValueError("plane 'side' must be 'above', 'below' or 'band'")


def select_facing(cloud, direction="up", max_angle=35.0, up="+z", min_flatness=0.0):
    """Splats whose surface normal is within max_angle degrees of 'direction'.

    direction: 'up', 'down', 'vertical' (walls: normal horizontal), 'horizontal'
    (same as up), or a [x, y, z] vector. Normals come from each Gaussian's
    shortest axis, so only flat splats have a meaningful normal; min_flatness
    (0..1) optionally requires the splat to be flat: 1 - s_min/s_mid >= value.
    """
    ang = _num(max_angle, "max_angle")
    if not (0 < ang <= 90):
        raise ValueError("'max_angle' must be in (0, 90]")
    u = up_vector(up)
    n = splat_normals(cloud)
    cosang = np.cos(np.radians(ang))
    if isinstance(direction, str):
        if direction in ("up", "horizontal"):
            m = np.abs(n @ u) >= cosang
        elif direction == "down":
            m = np.abs(n @ u) >= cosang
        elif direction in ("vertical", "walls"):
            m = np.abs(n @ u) <= np.sin(np.radians(ang))
        else:
            raise ValueError("direction must be 'up', 'down', 'vertical', 'walls' or [x, y, z]")
    else:
        d = _vec3(direction, "direction")
        d /= np.linalg.norm(d)
        m = np.abs(n @ d) >= cosang
    mf = _num(min_flatness, "min_flatness")
    if mf > 0:
        s = np.sort(cloud.scales, axis=1)
        flat = 1.0 - s[:, 0] / np.maximum(s[:, 1], 1e-12)
        m &= flat >= mf
    return m


def connected_labels(xyz: np.ndarray, radius: float, opacity: np.ndarray | None = None,
                     min_opacity: float = 0.0):
    """Connected components where splats within 'radius' are linked. Returns labels (-1 = ignored)."""
    n = xyz.shape[0]
    use = np.ones(n, dtype=bool) if opacity is None else opacity >= min_opacity
    idx = np.nonzero(use)[0]
    labels = -np.ones(n, dtype=np.int64)
    if idx.size == 0:
        return labels
    tree = cKDTree(xyz[idx])
    pairs = tree.query_pairs(radius, output_type="ndarray")
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if pairs.size:
        g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(idx.size, idx.size))
    else:
        g = coo_matrix((idx.size, idx.size))
    _, lab = connected_components(g, directed=False)
    labels[idx] = lab
    return labels


def auto_link_radius(cloud, k: int = 4, factor: float = 3.0) -> float:
    """Link radius from the typical neighbour spacing (median k-th neighbour distance * factor)."""
    x = cloud.xyz
    tree = cKDTree(x)
    d, _ = tree.query(x, k=k + 1)
    return float(np.median(d[:, -1]) * factor)


def select_cluster(cloud, seed_point=None, radius=None, min_size=1, max_size=None, rank=None,
                   min_opacity=0.05):
    """Connected clusters.

    - seed_point [x,y,z]: the cluster containing the splat nearest to that point.
    - rank: 0 = largest cluster, 1 = second largest, ...
    - min_size / max_size: clusters whose splat count is in range.
    radius defaults to an automatic link radius.
    """
    r = auto_link_radius(cloud) if radius is None else _num(radius, "radius")
    if r <= 0:
        raise ValueError("'radius' must be > 0")
    lab = connected_labels(cloud.xyz, r, cloud.opacity, min_opacity)
    valid = lab >= 0
    counts = np.bincount(lab[valid]) if valid.any() else np.zeros(0, dtype=np.int64)
    if seed_point is not None:
        p = _vec3(seed_point, "seed_point")
        cand = np.nonzero(valid)[0]
        if cand.size == 0:
            return np.zeros(cloud.n, dtype=bool)
        j = cand[np.argmin(np.linalg.norm(cloud.xyz[cand] - p, axis=1))]
        return lab == lab[j]
    if rank is not None:
        order = np.argsort(-counts, kind="stable")
        rk = int(rank)
        if rk < 0 or rk >= len(order):
            raise ValueError(f"'rank' out of range; scene has {len(order)} clusters")
        return lab == order[rk]
    keep = counts >= int(min_size)
    if max_size is not None:
        keep &= counts <= int(max_size)
    m = np.zeros(cloud.n, dtype=bool)
    m[valid] = keep[lab[valid]]
    return m


# ---------------------------------------------------------------- expressions
SELECTORS = {
    "all": select_all,
    "box": select_box,
    "sphere": select_sphere,
    "color": select_color,
    "colour": select_color,
    "opacity": select_opacity,
    "height": select_height,
    "plane": select_plane,
    "facing": select_facing,
    "cluster": select_cluster,
}


def evaluate_selection(cloud, spec, up="+z") -> np.ndarray:
    """Evaluate a selection spec.

    spec may be None or "all", a dict {"type": ..., ...args}, or a boolean
    combination {"and": [..]}, {"or": [..]}, {"not": ..}. Selectors that take
    an up axis get the recipe's up unless they set their own.
    """
    if spec is None or spec == "all":
        return select_all(cloud)
    if isinstance(spec, list):  # list = AND
        m = select_all(cloud)
        for s in spec:
            m &= evaluate_selection(cloud, s, up)
        return m
    if not isinstance(spec, dict):
        raise ValueError(f"selection must be an object, a list, or 'all'; got {spec!r}")
    if "and" in spec:
        m = select_all(cloud)
        for s in spec["and"]:
            m &= evaluate_selection(cloud, s, up)
        return m
    if "or" in spec:
        m = np.zeros(cloud.n, dtype=bool)
        for s in spec["or"]:
            m |= evaluate_selection(cloud, s, up)
        return m
    if "not" in spec:
        return ~evaluate_selection(cloud, spec["not"], up)
    t = spec.get("type")
    if t not in SELECTORS:
        raise ValueError(f"unknown selection type {t!r}; valid: {sorted(set(SELECTORS))}, 'and', 'or', 'not'")
    args = {k: v for k, v in spec.items() if k != "type"}
    if t in ("height", "facing") and "up" not in args:
        args["up"] = up
    try:
        return SELECTORS[t](cloud, **args)
    except TypeError as e:
        raise ValueError(f"bad arguments for selection '{t}': {e}")

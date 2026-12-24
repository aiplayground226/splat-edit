"""Edit operations on Gaussian clouds.

Every operation returns (new_cloud, info_dict). Operations that change the set
of Gaussians also return provenance through info['source_index']: for each
output Gaussian, the index of the input Gaussian it came from (-1 = newly
created). Shape checks use provenance to compare the same splats before/after.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .geometry import (axis_angle_to_rotmat, quat_to_rotmat, rotmat_to_quat, up_vector)
from .plyio import SH_C0, GaussianCloud, concat_clouds, load_ply
from .selection import connected_labels


def _identity_prov(n):
    return np.arange(n, dtype=np.int64)


# ------------------------------------------------------------------ delete
def op_delete(cloud, mask):
    keep = ~mask
    out = cloud.subset(keep)
    return out, {"deleted": int(mask.sum()), "source_index": _identity_prov(cloud.n)[keep]}


def op_keep(cloud, mask):
    return cloud.subset(mask), {"deleted": int((~mask).sum()),
                                "source_index": _identity_prov(cloud.n)[mask]}


# ------------------------------------------------------------------ colour
def _apply_rgb_map_linear(cloud, mask, lin):
    # lin maps displayed colour (...,3) to (...,3) and is linear, so applying it
    # to the DC display colour and to every higher SH band transforms the
    # view-dependent colour exactly the same way.
    dc_rgb = 0.5 + SH_C0 * cloud.f_dc
    new_dc_rgb = lin(dc_rgb)
    dc = cloud.f_dc.copy()
    dc[mask] = (new_dc_rgb[mask] - 0.5) / SH_C0
    cloud.f_dc = dc
    if cloud.f_rest.shape[2] > 0:
        rest = cloud.f_rest
        vec = np.transpose(rest, (0, 2, 1))  # (N,K,3)
        new_vec = lin(vec)
        rest2 = rest.copy()
        rest2[mask] = np.transpose(new_vec, (0, 2, 1))[mask]
        cloud.f_rest = rest2


def hue_rotation_matrix(degrees: float) -> np.ndarray:
    # Linear RGB hue rotation around the grey axis (1,1,1).
    return axis_angle_to_rotmat([1.0, 1.0, 1.0], degrees)


def op_hue_shift(cloud, mask, degrees=0.0, saturation=1.0, brightness=1.0):
    # Shift hue (degrees), scale saturation around grey and scale brightness.
    # Works on all SH bands, so view-dependent shading and highlights keep their
    # structure; only the colour changes.
    degrees, saturation, brightness = float(degrees), float(saturation), float(brightness)
    if saturation < 0 or brightness < 0:
        raise ValueError("'saturation' and 'brightness' must be >= 0")
    out = cloud.copy()
    H = hue_rotation_matrix(degrees)

    def lin(v):
        r = v @ H.T
        mean = r.mean(axis=-1, keepdims=True)
        r = mean + saturation * (r - mean)
        return r * brightness

    _apply_rgb_map_linear(out, mask, lin)
    return out, {"recolored": int(mask.sum()), "source_index": _identity_prov(cloud.n)}


def op_recolor(cloud, mask, color=None, strength=1.0, mode="tint"):
    # Recolour while preserving shading.
    # mode 'tint': multiply colours by the target colour (like a coloured gel).
    # mode 'match': move each splat's hue and saturation toward the target while
    #   keeping its own brightness (luminance), so light/dark detail survives.
    # 'strength' 0..1 blends between original and recoloured.
    if color is None:
        raise ValueError("recolor needs 'color' [r, g, b] in 0..1")
    t = np.asarray(color, dtype=np.float64).reshape(-1)
    if t.shape[0] != 3 or np.any(t < 0) or np.any(t > 1):
        raise ValueError("'color' must be [r, g, b] with values in 0..1")
    s = float(strength)
    if not (0 <= s <= 1):
        raise ValueError("'strength' must be between 0 and 1")
    if mode not in ("tint", "match"):
        raise ValueError("'mode' must be 'tint' or 'match'")
    out = cloud.copy()
    lum_w = np.array([0.2126, 0.7152, 0.0722])
    if mode == "tint":
        f = t / max(t.max(), 1e-6)

        def lin(v):
            return v * (1 - s) + v * f * s
    else:
        tl = float(t @ lum_w)
        if tl < 1e-4:
            raise ValueError("'match' mode needs a target colour that is not black; use 'tint'")
        chroma = t / tl

        def lin(v):
            lum = v @ lum_w
            target = lum[..., None] * chroma
            return v * (1 - s) + target * s
    _apply_rgb_map_linear(out, mask, lin)
    return out, {"recolored": int(mask.sum()), "mode": mode, "source_index": _identity_prov(cloud.n)}


# ------------------------------------------------------------------ transform
def _parse_scale(scale):
    sc = np.asarray(scale, dtype=np.float64).reshape(-1)
    if sc.shape[0] == 1:
        sc = np.repeat(sc, 3)
    if sc.shape[0] != 3 or np.any(sc <= 0):
        raise ValueError("'scale' must be a positive number or [sx, sy, sz] > 0")
    return sc


def _rotation_from(rotate_axis, rotate_degrees):
    if rotate_axis is None and not rotate_degrees:
        return np.eye(3)
    if rotate_axis is None:
        raise ValueError("rotation needs 'rotate_axis' [x, y, z]")
    ax = np.asarray(rotate_axis, dtype=np.float64).reshape(-1)
    if ax.shape != (3,) or np.linalg.norm(ax) < 1e-12:
        raise ValueError("'rotate_axis' must be a non-zero [x, y, z]")
    return axis_angle_to_rotmat(ax, float(rotate_degrees))


def op_transform(cloud, mask, translate=None, rotate_axis=None, rotate_degrees=0.0,
                 scale=1.0, pivot=None):
    # Move / rotate / scale the selected Gaussians. Scale may be a number or
    # [sx, sy, sz]. Rotation uses rotate_axis and rotate_degrees around 'pivot'
    # (default: centre of the selection). Degree-1 SH is rotated with the object.
    out = cloud.copy()
    if not mask.any():
        return out, {"transformed": 0, "source_index": _identity_prov(cloud.n)}
    x = out.xyz
    p = x[mask].mean(0) if pivot is None else np.asarray(pivot, dtype=np.float64).reshape(-1)
    if p.shape != (3,):
        raise ValueError("'pivot' must be [x, y, z]")
    Rg = _rotation_from(rotate_axis, rotate_degrees)
    A = Rg @ np.diag(_parse_scale(scale))
    xm = (x[mask] - p) @ A.T + p
    if translate is not None:
        tr = np.asarray(translate, dtype=np.float64).reshape(-1)
        if tr.shape != (3,):
            raise ValueError("'translate' must be [x, y, z]")
        xm = xm + tr
    x2 = x.copy()
    x2[mask] = xm
    out.xyz = x2
    Rm = quat_to_rotmat(out.quats[mask])
    scl = out.scales[mask]
    M = A @ (Rm * scl[:, None, :])
    U, sig, _ = np.linalg.svd(M)
    flip = np.linalg.det(U) < 0
    U[flip, :, 2] *= -1
    q = out.quats.copy()
    q[mask] = rotmat_to_quat(U)
    out.quats = q
    ls = out.log_scales.copy()
    ls[mask] = np.log(np.maximum(sig, 1e-12))
    out.set_cols(["scale_0", "scale_1", "scale_2"], ls)
    if not np.allclose(Rg, np.eye(3)) and out.f_rest.shape[2] >= 3:
        # degree-1 SH: per channel coefficients [c_y, c_z, c_x]; the linear
        # colour term is c_x*(-C1)*dx + c_y*(-C1)*dy + c_z*(C1)*dz, so the
        # direction vector d = (-c_x, -c_y, c_z) rotates with the object.
        rest = out.f_rest
        cy, cz, cx = rest[:, :, 0], rest[:, :, 1], rest[:, :, 2]
        d = np.stack([-cx, -cy, cz], axis=-1)
        d2 = d @ Rg.T
        rest2 = rest.copy()
        rest2[mask, :, 0] = -d2[mask, :, 1]
        rest2[mask, :, 1] = d2[mask, :, 2]
        rest2[mask, :, 2] = -d2[mask, :, 0]
        out.f_rest = rest2
    return out, {"transformed": int(mask.sum()), "source_index": _identity_prov(cloud.n)}


def op_duplicate(cloud, mask, translate=None, rotate_axis=None, rotate_degrees=0.0, scale=1.0,
                 pivot=None):
    # Copy the selection and transform the copy; originals stay unchanged.
    sel = cloud.subset(mask)
    if sel.n and (translate is not None or rotate_axis is not None or rotate_degrees
                  or np.any(_parse_scale(scale) != 1.0)):
        sel, _ = op_transform(sel, np.ones(sel.n, bool), translate, rotate_axis, rotate_degrees,
                              scale, pivot)
    out = cloud.copy()
    out.data = concat_clouds([cloud, sel])
    prov = np.concatenate([_identity_prov(cloud.n), _identity_prov(cloud.n)[mask]])
    return out, {"duplicated": int(mask.sum()), "source_index": prov}


def _match_layout(src: GaussianCloud, tmpl: GaussianCloud) -> GaussianCloud:
    # Convert src to the property layout of tmpl (drop extras, pad missing SH with 0).
    if src.data.dtype == tmpl.data.dtype:
        return src
    data = np.zeros(src.n, dtype=tmpl.data.dtype)
    if "rot_0" in data.dtype.names:
        data["rot_0"] = 1.0
    for name in tmpl.data.dtype.names:
        if name in src.data.dtype.names:
            data[name] = src.data[name]
    return GaussianCloud(data=data, comments=list(tmpl.comments))


def op_merge(cloud, other_path=None, translate=None, rotate_axis=None, rotate_degrees=0.0, scale=1.0):
    # Append another 3DGS PLY, optionally transformed (around the origin).
    if not other_path:
        raise ValueError("merge needs 'other_path'")
    other = _match_layout(load_ply(other_path), cloud)
    if translate is not None or rotate_axis is not None or rotate_degrees or np.any(_parse_scale(scale) != 1.0):
        other, _ = op_transform(other, np.ones(other.n, bool), translate, rotate_axis,
                                rotate_degrees, scale, pivot=[0, 0, 0])
    out = cloud.copy()
    out.data = concat_clouds([cloud, other])
    prov = np.concatenate([_identity_prov(cloud.n), -np.ones(other.n, dtype=np.int64)])
    return out, {"merged": int(other.n), "source_index": prov}


# ------------------------------------------------------------------ opacity
def op_opacity(cloud, mask, multiply=None, set=None, fade_to=None, fade_axis=None, up="+z"):
    # Change opacity of the selection: multiply (factor), set (absolute 0..1), or
    # fade_to (multiplier at the far end of a gradient along fade_axis).
    out = cloud.copy()
    o = out.opacity
    modes = sum(v is not None for v in (multiply, set, fade_to))
    if modes != 1:
        raise ValueError("opacity needs exactly one of 'multiply', 'set', 'fade_to'")
    if multiply is not None:
        f = float(multiply)
        if f < 0:
            raise ValueError("'multiply' must be >= 0")
        o[mask] = o[mask] * f
    elif set is not None:
        v = float(set)
        if not (0 <= v <= 1):
            raise ValueError("'set' must be between 0 and 1")
        o[mask] = v
    else:
        ft = float(fade_to)
        if not (0 <= ft <= 1):
            raise ValueError("'fade_to' must be between 0 and 1")
        if fade_axis is None or fade_axis == "up":
            ax = up_vector(up)
        else:
            ax = np.asarray(fade_axis, dtype=np.float64).reshape(-1)
            if ax.shape != (3,) or np.linalg.norm(ax) < 1e-12:
                raise ValueError("'fade_axis' must be 'up' or a non-zero [x, y, z]")
            ax = ax / np.linalg.norm(ax)
        h = cloud.xyz @ ax
        if mask.any():
            lo, hi = h[mask].min(), h[mask].max()
            tn = (h - lo) / max(hi - lo, 1e-12)
            o[mask] = o[mask] * (1 - (1 - ft) * tn[mask])
    out.opacity = o
    return out, {"changed": int(mask.sum()), "source_index": _identity_prov(cloud.n)}


# ------------------------------------------------------------------ cleanup
def op_clean(cloud, mask=None, min_opacity=0.02, outlier_neighbors=8, outlier_std=2.0,
             max_scale_factor=0.0, remove_small_clusters=False, cluster_max_size=30,
             cluster_radius=None, remove_floaters=True, outlier_percentile=99.7):
    # Remove floaters and outliers:
    # - min_opacity: drop nearly invisible splats.
    # - floaters: statistical outliers whose mean distance to k nearest
    #   neighbours is above outlier_percentile (and above mean + outlier_std*std).
    # - max_scale_factor > 0: drop splats whose largest axis exceeds this
    #   multiple of the median largest axis (oversized blobs).
    # - small clusters (off by default): drop connected components with
    #   <= cluster_max_size splats. Only enable it when detached bits are junk.
    # Only splats inside 'mask' can be removed.
    n = cloud.n
    if mask is None:
        mask = np.ones(n, bool)
    o = cloud.opacity
    x = cloud.xyz
    drop = np.zeros(n, bool)
    reasons = {}
    if min_opacity and min_opacity > 0:
        d = mask & (o < float(min_opacity))
        reasons["low_opacity"] = int(d.sum())
        drop |= d
    solid = mask & ~drop
    if remove_floaters and solid.sum() > outlier_neighbors + 1:
        # Robust version: a splat is a floater only if its mean neighbour
        # distance is above the given percentile of the scene. Sparse but real
        # surfaces are not removed just because density varies.
        k = int(outlier_neighbors)
        tree = cKDTree(x[solid])
        dist, _ = tree.query(x[solid], k=k + 1)
        md = dist[:, 1:].mean(1)
        pct = float(outlier_percentile)
        if not (50 <= pct < 100):
            raise ValueError("'outlier_percentile' must be in [50, 100)")
        thr_pct = np.percentile(md, pct)
        thr_std = md.mean() + float(outlier_std) * md.std()
        thr = max(thr_pct, thr_std)
        idx = np.nonzero(solid)[0]
        d = np.zeros(n, bool)
        d[idx[md > thr]] = True
        reasons["statistical_outliers"] = int(d.sum())
        drop |= d
    if max_scale_factor and max_scale_factor > 0:
        smax = cloud.scales.max(1)
        med = np.median(smax[mask]) if mask.any() else np.median(smax)
        d = mask & ~drop & (smax > float(max_scale_factor) * med)
        reasons["oversized"] = int(d.sum())
        drop |= d
    n_clusters = 0
    if remove_small_clusters:
        idx = np.nonzero(mask & ~drop)[0]
        if idx.size:
            if cluster_radius is None:
                tree = cKDTree(x[idx])
                dd, _ = tree.query(x[idx], k=min(5, idx.size))
                r = float(np.median(dd[:, -1]) * 3.0)
            else:
                r = float(cluster_radius)
            lab = connected_labels(x[idx], r)
            cnt = np.bincount(lab)
            n_clusters = int(len(cnt))
            small = cnt[lab] <= int(cluster_max_size)
            small &= lab != np.argmax(cnt)
            d = np.zeros(n, bool)
            d[idx[small]] = True
            reasons["small_clusters"] = int(d.sum())
            drop |= d
    out = cloud.subset(~drop)
    return out, {"removed": int(drop.sum()), "reasons": reasons, "clusters_found": n_clusters,
                 "source_index": _identity_prov(n)[~drop]}

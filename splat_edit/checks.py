"""Automatic shape checks.

After an edit, compare every connected cluster of the *original* Gaussians with
the same Gaussians in the result (tracked by provenance). Flags clusters whose
bounding box or PCA aspect ratios drift, which catches problems like a thin
pole turning into a blob. Added Gaussians (snow, clouds, fog) are ignored for
the shape comparison and reported separately, plus a 'bulk' check that measures
how far added splats stick out sideways from thin structures.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .selection import connected_labels


def _pca_extents(x: np.ndarray):
    if len(x) < 4:
        return np.zeros(3), np.zeros(3)
    c = x - x.mean(0)
    cov = c.T @ c / len(x)
    w, v = np.linalg.eigh(cov)
    order = np.argsort(-w)
    w, v = w[order], v[:, order]
    proj = c @ v
    ext = np.percentile(proj, 99, axis=0) - np.percentile(proj, 1, axis=0)
    return np.sqrt(np.maximum(w, 0)), ext


def _ratios(e):
    e = np.maximum(np.asarray(e, float), 1e-12)
    return np.array([e[1] / e[0], e[2] / e[0]])


def cluster_scene(cloud, radius=None, min_opacity=0.05):
    x = cloud.xyz
    if radius is None:
        tree = cKDTree(x)
        d, _ = tree.query(x, k=min(5, len(x)))
        radius = float(np.median(d[:, -1]) * 3.0)
    return connected_labels(x, radius, cloud.opacity, min_opacity), radius


def shape_check(before, after, source_index, cluster_radius=None, min_cluster=40,
                drift_tol=0.08, max_clusters=200):
    """Return a report dict. source_index maps each 'after' Gaussian to its 'before' index (-1 = new)."""
    src = np.asarray(source_index)
    labels, radius = cluster_scene(before, cluster_radius)
    valid = labels >= 0
    counts = np.bincount(labels[valid]) if valid.any() else np.zeros(0, int)
    order = np.argsort(-counts, kind="stable")
    # map before index -> after index (first occurrence)
    inv = -np.ones(before.n, dtype=np.int64)
    ok = src >= 0
    inv[src[ok][::-1]] = np.nonzero(ok)[0][::-1]
    xb, xa = before.xyz, after.xyz
    sb, sa = before.scales, after.scales
    clusters = []
    flagged = 0
    for cid in order[:max_clusters]:
        if counts[cid] < min_cluster:
            continue
        bi = np.nonzero(labels == cid)[0]
        ai = inv[bi]
        kept = ai >= 0
        entry = {"cluster": int(cid), "splats": int(len(bi)), "kept": int(kept.sum()),
                 "removed": int((~kept).sum())}
        if kept.sum() < 4:
            entry["status"] = "removed"
            clusters.append(entry)
            continue
        _, eb = _pca_extents(xb[bi][kept])
        _, ea = _pca_extents(xa[ai[kept]])
        rb, ra = _ratios(eb), _ratios(ea)
        size_b = float(np.linalg.norm(eb))
        size_a = float(np.linalg.norm(ea))
        drift = float(np.max(np.abs(ra - rb) / np.maximum(rb, 0.05)))
        scale_ratio = size_a / max(size_b, 1e-12)
        moved = float(np.median(np.linalg.norm(xa[ai[kept]] - xb[bi][kept], axis=1)))
        sratio = float(np.median(sa[ai[kept]].max(1) / np.maximum(sb[bi[kept]].max(1), 1e-12)))
        thin = bool(rb[0] < 0.25)
        entry.update({
            "thin_structure": thin,
            "pca_ratio_before": [round(float(v), 4) for v in rb],
            "pca_ratio_after": [round(float(v), 4) for v in ra],
            "aspect_drift": round(drift, 4),
            "size_ratio": round(scale_ratio, 4),
            "median_move": round(moved, 6),
            "median_splat_scale_ratio": round(sratio, 4),
        })
        bad = drift > drift_tol or abs(scale_ratio - 1) > drift_tol or abs(sratio - 1) > 0.25
        entry["status"] = "FLAG" if bad else "ok"
        flagged += int(bad)
        clusters.append(entry)
    added = int((src < 0).sum())
    return {
        "clusters_checked": len(clusters),
        "clusters_flagged": flagged,
        "added_splats": added,
        "cluster_radius": radius,
        "drift_tolerance": drift_tol,
        "clusters": clusters,
        "passed": flagged == 0,
    }


def thin_structure_bulk_check(before, after, source_index, up="+z", thin_ratio=0.25,
                              min_cluster=40, growth_tol=0.35):
    """For thin clusters (poles, stems), measure how much the visible width grows
    when added splats near the cluster are included. Reports growth of the
    horizontal extent relative to the cluster's own width."""
    from .geometry import up_vector, scene_scale

    src = np.asarray(source_index)
    u = up_vector(up)
    labels, radius = cluster_scene(before, None)
    valid = labels >= 0
    counts = np.bincount(labels[valid]) if valid.any() else np.zeros(0, int)
    new_idx = np.nonzero(src < 0)[0]
    out = []
    if len(new_idx) == 0:
        return {"thin_clusters": 0, "flagged": 0, "clusters": []}
    xa = after.xyz
    tree_new = cKDTree(xa[new_idx])
    flagged = 0
    for cid in np.argsort(-counts):
        if counts[cid] < min_cluster:
            continue
        bi = np.nonzero(labels == cid)[0]
        xb = before.xyz[bi]
        std, ext = _pca_extents(xb)
        if _ratios(ext)[0] >= thin_ratio:
            continue
        width = float(np.sort(ext)[1])
        # added splats close to this cluster
        near = tree_new.query_ball_point(xb, r=max(3 * radius, 0.5 * width))
        ids = np.unique(np.concatenate([n for n in near if len(n)])) if any(len(n) for n in near) else np.zeros(0, int)
        if len(ids) == 0:
            out.append({"cluster": int(cid), "splats": int(len(bi)), "added_nearby": 0, "width_growth": 0.0, "status": "ok"})
            continue
        comb = np.concatenate([xb, xa[new_idx[ids]]])
        _, ext2 = _pca_extents(comb)
        # compare extents perpendicular to the long axis: use the two smaller PCA extents
        w2 = float(np.sort(ext2)[1])
        growth = w2 / max(width, 1e-12) - 1
        bad = growth > growth_tol
        flagged += int(bad)
        out.append({"cluster": int(cid), "splats": int(len(bi)), "added_nearby": int(len(ids)),
                    "width_growth": round(float(growth), 4), "status": "FLAG" if bad else "ok"})
    return {"thin_clusters": len(out), "flagged": flagged, "clusters": out}


def find_thin_parts(cloud, k=24, linearity=0.55, min_opacity=0.05, max_points=250000, seed=0):
    """Find thin, elongated parts (poles, stems, leaf blades) by local PCA.

    A splat is 'thin' when its k nearest neighbours form an elongated
    neighbourhood: (l1 - l2) / l1 >= linearity, with l1 >= l2 >= l3 the local
    PCA extents. Thin splats are grouped into connected parts.
    Returns (labels_per_splat, n_parts) with -1 for non-thin splats.
    """
    x = cloud.xyz
    n = len(x)
    cand = np.nonzero(cloud.opacity >= min_opacity)[0]
    rng = np.random.default_rng(seed)
    if len(cand) > max_points:
        cand = np.sort(rng.choice(cand, max_points, replace=False))
    tree = cKDTree(x[cand])
    kk = min(k, len(cand))
    _, nb = tree.query(x[cand], k=kk)
    P = x[cand][nb]  # (M, k, 3)
    C = P - P.mean(1, keepdims=True)
    cov = np.einsum("mki,mkj->mij", C, C) / kk
    w = np.linalg.eigvalsh(cov)[:, ::-1]
    l = np.sqrt(np.maximum(w, 0))
    lin = (l[:, 0] - l[:, 1]) / np.maximum(l[:, 0], 1e-12)
    planar_or_thin = lin >= linearity
    thin_idx = cand[planar_or_thin]
    labels = -np.ones(n, dtype=np.int64)
    if len(thin_idx) == 0:
        return labels, 0
    xt = x[thin_idx]
    t2 = cKDTree(xt)
    d, _ = t2.query(xt, k=min(4, len(xt)))
    r = float(np.median(d[:, -1]) * 2.5)
    lab = connected_labels(xt, r)
    labels[thin_idx] = lab
    return labels, int(lab.max() + 1) if len(lab) else 0


def thin_parts_check(before, after, source_index, up="+z", min_part=25, growth_tol=0.35,
                     k=24, linearity=0.5, added_allowance=0.0, pole_angle_deg=35.0):
    """Check that thin parts (poles, stems, leaf blades) keep their shape.

    A part is flagged only when its own original splats drift: the sideways
    half-width grows (or shrinks) by more than growth_tol. Added effect splats
    (snow, clouds, fog) are measured and reported for information only.

    Thin parts are found by local PCA (elongated neighbourhoods) and grouped
    into connected pieces. For each piece:
      * original splats: compare the cross-section (mean of the two extents
        perpendicular to the piece axis) before vs after, in the same axes;
      * added splats (snow etc.): measure how far they extend past the piece's
        own silhouette *sideways*. For upright pieces (poles, stems) sideways
        means horizontally; for flat pieces (leaf blades) sideways means within
        the blade plane, perpendicular to its long axis. Material resting on
        top (snow depth) is allowed up to added_allowance.
    """
    from .geometry import up_vector

    u = up_vector(up)
    src = np.asarray(source_index)
    labels, nparts = find_thin_parts(before, k=k, linearity=linearity)
    inv = -np.ones(before.n, dtype=np.int64)
    ok = src >= 0
    inv[src[ok][::-1]] = np.nonzero(ok)[0][::-1]
    new_idx = np.nonzero(src < 0)[0]
    tree_new = cKDTree(after.xyz[new_idx]) if len(new_idx) else None
    parts = []
    flagged = 0
    if nparts == 0:
        return {"thin_parts": 0, "flagged": 0, "parts": [], "passed": True}
    counts = np.bincount(labels[labels >= 0])
    for pid in np.argsort(-counts):
        if counts[pid] < min_part:
            continue
        bi = np.nonzero(labels == pid)[0]
        ai = inv[bi]
        kept = ai >= 0
        if kept.sum() < 4:
            continue
        xb = before.xyz[bi][kept]
        c = xb.mean(0)
        _, v = np.linalg.eigh((xb - c).T @ (xb - c))
        v = v[:, ::-1]
        axis = v[:, 0]

        def pct_extent(vals):
            return float(np.percentile(vals, 98) - np.percentile(vals, 2))

        # sideways directions
        upright = abs(axis @ u) >= np.cos(np.radians(pole_angle_deg))
        if upright:
            a1 = np.cross(axis, u if abs(axis @ u) < 0.9 else np.array([1.0, 0, 0]))
            a1 /= np.linalg.norm(a1)
            a2 = np.cross(axis, a1)
            kind = "upright"
        else:
            a1 = v[:, 1]  # within-plane perpendicular to the long axis
            a2 = None
            kind = "flat"
        pb1 = (xb - c) @ a1
        lo1, hi1 = np.percentile(pb1, 2), np.percentile(pb1, 98)
        half_b = 0.5 * (hi1 - lo1)
        if a2 is not None:
            pb2 = (xb - c) @ a2
            half_b = 0.5 * (half_b + 0.5 * (np.percentile(pb2, 98) - np.percentile(pb2, 2)))
        xa = after.xyz[ai[kept]]
        pa1 = (xa - c) @ a1
        half_a = 0.5 * (np.percentile(pa1, 98) - np.percentile(pa1, 2))
        if a2 is not None:
            pa2 = (xa - c) @ a2
            half_a = 0.5 * (half_a + 0.5 * (np.percentile(pa2, 98) - np.percentile(pa2, 2)))
        g1 = half_a / max(half_b, 1e-12) - 1

        added_near = 0
        g_added = 0.0
        if tree_new is not None:
            rr = max(4.0 * half_b, 1e-9)
            near = tree_new.query_ball_point(xb, r=rr)
            ids = np.unique(np.concatenate([q for q in near if len(q)])) if any(len(q) for q in near) else np.zeros(0, int)
            if len(ids):
                P = after.xyz[new_idx[ids]]
                # keep only added splats alongside the piece (within its length)
                t = (P - c) @ axis
                tb = (xb - c) @ axis
                along = (t >= np.percentile(tb, 2)) & (t <= np.percentile(tb, 98))
                P = P[along]
                added_near = int(len(P))
                if added_near:
                    d1 = np.abs((P - c) @ a1 - 0.5 * (lo1 + hi1))
                    if a2 is not None:
                        d2 = np.abs((P - c) @ a2 - 0.5 * (np.percentile(pb2, 2) + np.percentile(pb2, 98)))
                        d = np.sqrt(d1 ** 2 + d2 ** 2)
                    else:
                        d = d1
                    ext = float(np.percentile(d, 95))
                    g_added = ext / max(half_b, 1e-12) - 1 - added_allowance / max(half_b, 1e-12)
        # Flags are based only on how the original splats of the part drifted.
        # Added effect splats (snow, clouds, fog) are reported but never flag.
        bad = g1 > growth_tol or g1 < -growth_tol
        flagged += int(bad)
        parts.append({"part": int(pid), "kind": kind, "splats": int(len(bi)),
                      "half_width_before": round(float(half_b), 6),
                      "growth_original_splats": round(float(g1), 4),
                      "added_alongside": added_near,
                      "sideways_growth_from_added": round(float(max(g_added, -1)), 4),
                      "status": "FLAG" if bad else "ok"})
    return {"thin_parts": len(parts), "flagged": flagged, "growth_tolerance": growth_tol,
            "parts": parts, "passed": flagged == 0}

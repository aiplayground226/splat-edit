"""Scene-aware effects: snow, clouds and fog.

Snow is *added* as new, thin, flat Gaussians resting on upward-facing,
sky-exposed surfaces. Existing Gaussians are never moved or inflated, so thin
structures such as poles, stems and leaf edges keep their shape. Heavy snow
covers vegetation: green splats under or right beside the snow layer are
whitened / buried instead of poking through.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .geometry import quat_to_rotmat, rotmat_to_quat, scene_scale, splat_normals, up_vector
from .plyio import SH_C0, concat_clouds, make_cloud_like
from .selection import rgb_to_hsv


# ------------------------------------------------------------------ helpers
def horizontal_basis(up):
    a = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(up, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    return e1, e2


def frame_from_up_normal(normals: np.ndarray, up: np.ndarray) -> np.ndarray:
    # Rotation matrices whose third column is the (sign-fixed) normal and whose
    # other columns span the surface plane.
    n = normals.copy()
    flip = (n @ up) < 0
    n[flip] *= -1
    a = np.tile(np.array([1.0, 0.0, 0.0]), (len(n), 1))
    alt = np.tile(np.array([0.0, 1.0, 0.0]), (len(n), 1))
    a[np.abs(n[:, 0]) > 0.9] = alt[np.abs(n[:, 0]) > 0.9]
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True) + 1e-12
    t2 = np.cross(n, t1)
    return np.stack([t1, t2, n], axis=2)


def value_noise_2d(p: np.ndarray, seed: int = 0, octaves: int = 3) -> np.ndarray:
    # Smooth value noise in [0,1] at 2D points p (N,2), in grid units.
    rng = np.random.default_rng(seed)
    out = np.zeros(len(p))
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        freq = 2.0 ** o
        q = p * freq
        i0 = np.floor(q).astype(np.int64)
        f = q - i0
        f = f * f * (3 - 2 * f)
        # hash lattice corners deterministically
        def h(ix, iy):
            v = np.sin(ix * 127.1 + iy * 311.7 + seed * 74.7 + o * 19.19) * 43758.5453
            return v - np.floor(v)
        v00 = h(i0[:, 0], i0[:, 1])
        v10 = h(i0[:, 0] + 1, i0[:, 1])
        v01 = h(i0[:, 0], i0[:, 1] + 1)
        v11 = h(i0[:, 0] + 1, i0[:, 1] + 1)
        v = (v00 * (1 - f[:, 0]) + v10 * f[:, 0]) * (1 - f[:, 1]) + (v01 * (1 - f[:, 0]) + v11 * f[:, 0]) * f[:, 1]
        out += amp * v
        tot += amp
        amp *= 0.5
    return out / tot


def _surface_grid(x, h, solid, cell, pct=92.0):
    # Top-surface height map on a horizontal grid. Returns origin, heights (gx,gy), counts.
    e = x[:, :2]
    lo = e.min(0) - 2 * cell
    ij = np.floor((e - lo) / cell).astype(np.int64)
    shape = tuple(ij.max(0) + 3)
    H = np.full(shape, -np.inf)
    cnt = np.zeros(shape, dtype=np.int64)
    # high percentile per cell via sorting
    order = np.lexsort((h, ij[:, 1], ij[:, 0]))
    ij_s, h_s = ij[order], h[order]
    keys = ij_s[:, 0] * shape[1] + ij_s[:, 1]
    starts = np.r_[0, np.nonzero(np.diff(keys))[0] + 1]
    ends = np.r_[starts[1:], len(keys)]
    for s, t in zip(starts, ends):
        k = keys[s]
        H[k // shape[1], k % shape[1]] = np.percentile(h_s[s:t], pct)
        cnt[k // shape[1], k % shape[1]] = t - s
    return lo, H, cnt


def _spill_level(Z, valid):
    """Spill (fill) level of the height map Z over the valid footprint.

    Treats the footprint as a terrain that water floods from its outer rim and
    from any hole in it: a cell's spill level is the lowest 'water level' at
    which it can be reached from the rim (the highest saddle on the easiest
    path). Spill depth = spill level - surface height. Pits below a rim, such
    as the ground outside and under a pot, get a large spill depth, while open
    surfaces and the tops of leaves get little or none."""
    import heapq
    sh = Z.shape
    L = np.full(sh, np.inf)
    bnd = valid & ndimage.binary_dilation(~valid)
    L[bnd] = Z[bnd]
    ii, jj = np.nonzero(bnd)
    heap = [(Z[i, j], i, j) for i, j in zip(ii, jj)]
    heapq.heapify(heap)
    nb = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    while heap:
        l, i, j = heapq.heappop(heap)
        if l > L[i, j]:
            continue
        for di, dj in nb:
            a, b_ = i + di, j + dj
            if 0 <= a < sh[0] and 0 <= b_ < sh[1] and valid[a, b_]:
                nl = max(l, Z[a, b_])
                if nl < L[a, b_]:
                    L[a, b_] = nl
                    heapq.heappush(heap, (nl, a, b_))
    return L


SPILL_CLEANUP_FRAC = 0.04   # drop snow whose spill depth exceeds this share of the scene size
LEAF_WHITEN_SCALE = 0.82   # v8: blend a little less snow colour into leaves (snow-capped, not painted)
# v9: leaf whitening only on upward-facing leaf tops. A leaf splat counts as a
# top when it is within LEAF_TOP_MARGIN (share of scene size) below the local
# top of the foliage in a horizontal neighbourhood of radius LEAF_TOP_RADIUS;
# sides and undersides lie further below that local top and stay green.
LEAF_TOP_RADIUS = 0.008
LEAF_TOP_MARGIN = 0.010
LEAF_TOP_STRENGTH = (0.60, 0.30)   # top whitening multiplier = 0.60 + 0.30 * cover (rises gently with amount)
SOIL_LEVEL_PCTL = 10.0
# ground-snow styling (large ground planes only)
GROUND_BAND = 0.012          # cells within this share of scene size of the ground level count as ground
GROUND_SCENE_FRAC = (0.45, 0.70)  # share of valid cells at ground level: below 0.45 no styling, above 0.70 full
GROUND_VAR = 0.30            # amplitude of low-frequency depth variation on the ground
GROUND_THIN = 0.30           # depth reduction on exposed open flats
GROUND_DRIFT = 0.0          # extra depth piled against vertical objects
GROUND_DRIFT_WIDTH = 0.035   # drift width as a share of scene size
RAISED_CAP_FRAC = 0.18       # snow on a raised object is at most this share of its height above ground
HILLSHADE = 0.36             # strength of directional shading of the snow top
HOLLOWS_BLUE = 0.35          # blend toward cool blue-grey in hollows
SPARKLE = 0.35
OBJECT_HALO_WIDTH = 0.040     # ground within this share of scene size of a tall footprint is rebuilt
OBJECT_FOOT_DRIFT = 0.18     # small solid drift right against the object foot
OBJECT_FOOT_DRIFT_WIDTH = 0.03   # drift width as a share of scene size


# ------------------------------------------------------------------ snow (depth version)
def _grid_coords(horiz, cell, pad=4):
    lo = horiz.min(0) - pad * cell
    ij = np.floor((horiz - lo) / cell).astype(np.int64)
    shape = tuple(ij.max(0) + pad + 1)
    return lo, ij, shape


def _grouped_top(ij, h, shape, pct=90.0):
    """Per-cell high percentile of h. Returns (H, count) with -inf / 0 where empty."""
    H = np.full(shape, -np.inf)
    cnt = np.zeros(shape, dtype=np.int64)
    order = np.lexsort((h, ij[:, 1], ij[:, 0]))
    ij_s, h_s = ij[order], h[order]
    keys = ij_s[:, 0] * shape[1] + ij_s[:, 1]
    starts = np.r_[0, np.nonzero(np.diff(keys))[0] + 1]
    ends = np.r_[starts[1:], len(keys)]
    flatH, flatC = H.ravel(), cnt.ravel()
    for s, t in zip(starts, ends):
        flatH[keys[s]] = np.percentile(h_s[s:t], pct) if t - s > 2 else h_s[t - 1]
        flatC[keys[s]] = t - s
    return H, cnt


def _smooth_masked(V, mask, sigma):
    w = ndimage.gaussian_filter(mask.astype(float), sigma)
    return ndimage.gaussian_filter(np.where(mask, V, 0.0) * mask, sigma) / np.maximum(w, 1e-9), w


def effect_snow(cloud, amount=0.6, up="+z", max_slope_deg=55.0, thickness=None,
                coverage=1.0, vegetation="auto", vegetation_cover=None, seed=0,
                region=None, snow_color=(0.93, 0.95, 1.0), min_opacity=0.3,
                density=1.0, dusting=0.35, grid=None, spill_cleanup=True):
    """Add snow as new splats piled with real depth on upward, sky-exposed surfaces.

    The snow is a height field built on a horizontal grid over the scene's top
    surfaces: depth grows with exposure and amount, is smoothed into soft
    drifts and rounded off toward drop-offs and edges (distance-to-edge
    falloff). The volume between the surface and the snow top is filled with
    layers of soft, mostly opaque, slightly blue-white splats, so the snow has
    visible thickness from the side. Existing splats are never moved, scaled or
    tinted, except vegetation (green foliage), which is whitened where heavy
    snow buries or dusts it. Thin vertical parts such as poles only get snow on
    their upward-facing top, which the edge falloff keeps to a small cap.
    """
    n = cloud.n
    amount = float(amount)
    if not (0 < amount <= 1):
        raise ValueError("'amount' must be in (0, 1]")
    coverage = float(coverage)
    if not (0 < coverage <= 1):
        raise ValueError("'coverage' must be in (0, 1]")
    if not (0 < float(max_slope_deg) < 90):
        raise ValueError("'max_slope_deg' must be between 0 and 90")
    u = up_vector(up)
    e1, e2 = horizontal_basis(u)
    x = cloud.xyz
    size = scene_scale(x)
    rng = np.random.default_rng(seed)

    scales = cloud.scales
    srt = np.sort(scales, axis=1)
    spacing = float(np.median(srt[:, 1]))
    horiz = np.stack([x @ e1, x @ e2], axis=1)
    h = x @ u
    solid = cloud.opacity >= float(min_opacity)
    if region is not None:
        solid &= np.asarray(region, bool)
    if solid.sum() < 10:
        raise ValueError("not enough solid splats to place snow on")

    # grid resolution: a few splat spacings, fine enough for leaf-scale features
    ext = horiz[solid].max(0) - horiz[solid].min(0)
    if grid is None:
        cell = float(np.clip(2.2 * spacing, max(ext) / 700.0, max(ext) / 150.0))
    else:
        cell = float(grid)
    lo, ij_all, shape = _grid_coords(horiz, cell)
    ij_s = ij_all[solid]
    H, cnt = _grouped_top(ij_s, h[solid], shape)
    occupied = np.isfinite(H)

    # fill pin-holes (cells with no splat but surrounded by surface)
    mx = ndimage.maximum_filter(np.where(occupied, H, -np.inf), size=3)
    nb_cnt = ndimage.uniform_filter(occupied.astype(float), size=3) * 9
    holes = ~occupied & (nb_cnt >= 6) & np.isfinite(mx)
    H = np.where(holes, mx, H)
    valid = np.isfinite(H)
    # close pinholes in the footprint and fill enclosed holes (small gaps in the
    # surface seen from above), otherwise every gap acts like an edge
    fp = ndimage.binary_closing(valid, iterations=1)
    fp = ndimage.binary_fill_holes(fp)
    new = fp & ~valid
    if new.any():
        _, (ni, nj) = ndimage.distance_transform_edt(~valid, return_indices=True)
        H = np.where(new, H[ni, nj], H)
        # raised neighbours should win for filled gaps: use local max of valid
        mx = ndimage.maximum_filter(np.where(valid, H, -np.inf), size=3)
        H = np.where(new & np.isfinite(mx), mx, H)
    valid = fp & np.isfinite(H)

    # Structure height: median-filtered top surface. Raw top heights of noisy
    # captures jump by several splat sizes between neighbouring cells, so slope
    # and drop-offs are measured on a robust, slightly smoothed surface at a
    # scale of a few cells; snow itself still rests on the raw top.
    Hf0 = np.where(valid, H, np.nan)
    # close narrow pits: cells whose column only caught geometry far below the
    # surrounding surface (gaps in sparse / noisy surfaces)
    Hm = ndimage.grey_closing(np.where(valid, H, -1e9), size=3)
    Hm = np.where(valid, Hm, H)
    sig_s = max(1.0, 0.006 * size / cell)
    Hs, _ = _smooth_masked(Hm, valid, sig_s)
    Hs = np.where(valid, Hs, 0.0)
    gy, gx = np.gradient(Hs, cell)
    slope_cos = 1.0 / np.sqrt(1.0 + gx * gx + gy * gy)
    slope_ok = slope_cos >= np.cos(np.radians(float(max_slope_deg)))
    # Small-feature support: pebbles, gravel and ridged leaves are steep on
    # every side at splat scale, but snow blankets small roughness. Also accept
    # cells whose slope is gentle on a surface smoothed at the scale of a full
    # snow layer. Large steep faces (walls, leaf sides) stay steep at that scale.
    tmax_nom = 0.026 * size
    sig_b = max(sig_s, 1.5 * tmax_nom / cell)
    Hb, _ = _smooth_masked(Hm, valid, sig_b)
    Hb = np.where(valid, Hb, 0.0)
    gyb, gxb = np.gradient(Hb, cell)
    slope_cos_b = 1.0 / np.sqrt(1.0 + gxb * gxb + gyb * gyb)
    slope_ok_b = slope_cos_b >= np.cos(np.radians(float(max_slope_deg)))
    slope_ok = slope_ok | slope_ok_b

    # sky openness: sheltered if much higher surfaces stand close by
    rad = max(2, int(round(0.05 * size / cell)))
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    disk = (xx * xx + yy * yy) <= rad * rad
    around = ndimage.maximum_filter(np.where(valid, Hb, -np.inf), footprint=disk)
    depth_below = np.clip(np.where(valid, around - Hb, 0.0), 0, None)
    openness = np.exp(-depth_below / (0.06 * size))

    support = valid & slope_ok
    if coverage < 1 and support.any():
        gp = np.stack(np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij"), -1).reshape(-1, 2)
        noise = value_noise_2d(gp * cell / (0.08 * size), seed=seed).reshape(shape)
        support &= noise > np.quantile(noise[support], 1 - coverage)

    slope_cos = np.maximum(slope_cos, slope_cos_b)
    slope_f = np.clip((slope_cos - np.cos(np.radians(float(max_slope_deg)))) /
                      max(1e-6, 1 - np.cos(np.radians(float(max_slope_deg)))), 0, 1) ** 0.5

    if thickness is None:
        tmax = 0.028 * size * (0.30 + 0.70 * amount)
    else:
        tmax = float(thickness)
        if tmax <= 0:
            raise ValueError("'thickness' must be > 0")

    # Edges and drop-offs. Snow slides off edges, so its depth falls smoothly
    # toward the rim of each surface and toward places where the surface drops
    # away. The falloff distance scales with the snow depth, but never exceeds
    # a share of the surface's own width, so narrow tops (leaves, the rim of a
    # pot, a lamp cap) keep a rounded ridge of snow instead of losing it all.
    big = 10.0 * size
    Hv = np.where(valid, Hs, -big)
    local_low = ndimage.minimum_filter(Hv, size=5)
    drop = Hs - local_low
    boundary = ~ndimage.binary_erosion(valid, iterations=1)
    dropoff = valid & (drop > np.maximum(3.5 * tmax, 6.0 * cell))
    edge = valid & (boundary | dropoff)
    core = support & ~edge
    dist = ndimage.distance_transform_edt(~edge)
    half_width = ndimage.distance_transform_edt(valid & ~dropoff)
    # local feature half-width: max distance-to-boundary in the neighbourhood
    lw = ndimage.maximum_filter(half_width, size=max(3, int(round(2.0 * tmax / cell)) * 2 + 1))
    fall_cells = np.clip(np.minimum(max(1.2, 0.6 * tmax / cell), 0.6 * lw), 0.8, None)
    edge_f = np.clip(dist / fall_cells, 0, 1)
    edge_f = edge_f * edge_f * (3 - 2 * edge_f)
    edge_f = np.where(support, np.maximum(edge_f, 0.0), 0.0)
    # Feature size: lw is the local half-width of the surface patch. Patches
    # narrower than a few snow depths are 'small'; on them every falloff
    # (edge, shelter) is made gentler so snow keeps its depth and joins up.
    ref_w = 3.0 * max(tmax / cell, 1.0)
    small = np.clip(1.0 - lw / ref_w, 0.0, 1.0)
    small = ndimage.gaussian_filter(small, 1.0)
    edge_f = edge_f ** (1.0 - 0.7 * small)
    narrow = support & (lw <= 2.0)

    open_f = 0.35 + 0.65 * openness
    open_f = open_f + (1.0 - open_f) * 0.8 * small
    depth = tmax * (0.45 + 0.55 * slope_f) * open_f * edge_f
    depth = np.where(support, depth, 0.0)
    # soft drifts
    drift = 0.85 + 0.3 * value_noise_2d(
        np.stack(np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij"), -1).reshape(-1, 2) * cell / (0.05 * size),
        seed=seed + 7).reshape(shape)
    depth *= drift
    dsm, wsum = _smooth_masked(depth, support, max(0.8, 0.35 * float(np.max(fall_cells))))
    depth = np.where(support, 0.35 * depth + 0.65 * dsm, 0.0)
    second = 0.45 + 0.55 * edge_f
    second = second + (1.0 - second) * 0.8 * small
    depth = np.where(support, depth * second, 0.0)
    # rounded blanket: the snow top follows a smoothed envelope of the surface,
    # so snow fills the gaps between pebbles and rounds over them
    Ts, _ = _smooth_masked(np.where(support, Hm + depth, 0.0), support, 0.6 * max(tmax / cell, 1.0))
    newdepth = np.where(support, Ts - Hm, 0.0)
    newdepth = np.clip(newdepth, 0.0, 1.6 * tmax)
    # keep edge rounding: don't refill where falloff thinned the snow at rims
    blend = support & (edge_f > 0.6)
    depth = np.where(blend, np.maximum(depth, newdepth), depth)
    min_depth = 0.10 * tmax

    # ---------------- ground snow: depth variation, drifts, object caps ----------------
    # On large ground planes (streets, pavements) a uniform depth reads as a flat
    # white slab, and a deep layer buries low furniture such as benches. Scenes
    # whose upward surfaces are mostly one ground level get:
    #   * soft low-frequency depth variation and thinner snow on exposed open flats,
    #   * small drifts piled against the foot of vertical objects,
    #   * a cap on snow depth over raised objects (bench seats, steps) relative to
    #     the object's height above the ground, so they read as snow-covered.
    # Scenes without a dominant ground plane (e.g. a potted plant) are untouched.
    gp = np.stack(np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij"), -1).reshape(-1, 2)
    ground_level = float(np.percentile(Hm[valid], 5.0))
    ground_like = valid & (np.abs(Hm - ground_level) <= GROUND_BAND * size)
    ground_frac = float(ground_like.sum()) / max(int(valid.sum()), 1)
    ground_scene = float(np.clip((ground_frac - GROUND_SCENE_FRAC[0]) /
                                 (GROUND_SCENE_FRAC[1] - GROUND_SCENE_FRAC[0]), 0.0, 1.0))
    ground_cells = support & ground_like
    raised_cells = support & (Hm > ground_level + GROUND_BAND * size)
    drift_gain = np.ones(shape)
    if ground_scene > 0 and support.any():
        lowf = value_noise_2d(gp * cell / (0.16 * size), seed=seed + 11, octaves=2).reshape(shape)
        midf = value_noise_2d(gp * cell / (0.06 * size), seed=seed + 13, octaves=2).reshape(shape)
        var = 1.0 + GROUND_VAR * ((lowf - 0.5) * 1.4 + (midf - 0.5) * 0.6)
        # exposed open flats: far from any raised object or vertical face, and fully open to the sky
        tall = valid & (Hm > ground_level + 2.0 * GROUND_BAND * size)
        tall |= ndimage.binary_dilation(~valid, iterations=1) & False
        dist_tall = ndimage.distance_transform_edt(~tall) * cell if tall.any() else np.full(shape, size)
        exposed = np.clip(dist_tall / (0.12 * size), 0.0, 1.0) * np.clip(openness, 0.0, 1.0)
        thin = 1.0 - GROUND_THIN * exposed
        # drifts: snow blown against vertical faces builds up at their foot
        vert = valid & (slope_cos_b < np.cos(np.radians(60.0)))
        obst = tall | vert
        if obst.any():
            dist_ob = ndimage.distance_transform_edt(~obst) * cell
        else:
            dist_ob = np.full(shape, size)
        drift_w = np.exp(-dist_ob / (GROUND_DRIFT_WIDTH * size))
        drift_n = 0.6 + 0.8 * value_noise_2d(gp * cell / (0.05 * size), seed=seed + 17, octaves=2).reshape(shape)
        drift_gain = 1.0 + GROUND_DRIFT * drift_w * drift_n
        gfac = var * thin * drift_gain
        gfac = 1.0 + ground_scene * (gfac - 1.0)
        depth = np.where(ground_cells, depth * gfac, depth)
        # cap snow on raised objects relative to their height above the ground
        hgt = np.clip(Hm - ground_level, 0.0, None)
        cap = np.maximum(RAISED_CAP_FRAC * hgt, 1.5 * min_depth)
        capped = np.minimum(depth, cap)
        # keep a little of the original variation on capped tops
        capped = np.where(depth > cap, cap * (0.92 + 0.08 * np.clip(depth / np.maximum(cap, 1e-9) - 1.0, 0, 1) + 0.0), depth)
        w_r = ground_scene
        depth = np.where(raised_cells, depth * (1.0 - w_r) + capped * w_r, depth)
        # Object-footprint halos. The rounded-blanket step smooths the envelope of
        # surface + snow; next to tall footprints (lamp arms, benches) that envelope
        # carries the object's height out over the ground and piles a raised ring of
        # snow there, while the edge falloff at the footprint rim strips the snow
        # right at the foot. Together they leave a moat and a detached, see-through
        # looking collar. Rebuild ground snow within OBJECT_HALO_WIDTH of a tall
        # footprint from the surrounding ground snow level, with only a small,
        # solid drift right against the object.
        low = valid & (Hm <= ground_level + GROUND_BAND * size)
        foot = tall | (valid & ~low)
        if foot.any():
            d_foot = ndimage.distance_transform_edt(~foot) * cell
            halo_w = OBJECT_HALO_WIDTH * size
            src = low & support & (d_foot >= halo_w) & (depth >= min_depth)
            zone = low & support & (d_foot < halo_w)
            if src.any() and zone.any():
                # smooth normalised extrapolation of the surrounding ground depth
                # (nearest-source fill leaves radial streaks, so it is not used)
                sig_r = max(3.0, 0.10 * size / cell)
                wv = ndimage.gaussian_filter(src.astype(float), sig_r)
                dv = ndimage.gaussian_filter(np.where(src, depth, 0.0), sig_r)
                ref = np.where(wv > 1e-4, dv / np.maximum(wv, 1e-12), np.median(depth[src]))
                # fade the correction out toward the edge of the halo
                wgt = np.clip((halo_w - d_foot) / (0.35 * halo_w), 0.0, 1.0)
                wgt = wgt * wgt * (3.0 - 2.0 * wgt)
                drift = 1.0 + OBJECT_FOOT_DRIFT * np.exp(-d_foot / (OBJECT_FOOT_DRIFT_WIDTH * size))
                target = ref * drift
                newd = depth * (1.0 - wgt) + target * wgt
                depth = np.where(zone, depth * (1.0 - ground_scene) + newd * ground_scene, depth)
    snow_cells = support & (depth >= min_depth)

    # ---------------- generate layered snow splats ----------------
    top = np.where(valid, Hm, 0.0)
    rs = 0.78 * cell                      # horizontal splat radius
    layer_h = 1.1 * cell                  # vertical spacing of layers
    ci, cj = np.nonzero(snow_cells)
    P, S, Q = [], [], []
    if len(ci):
        d_c = depth[ci, cj]
        base = top[ci, cj]
        nlay = np.maximum(1, np.ceil(d_c / layer_h).astype(int))
        rep_i = np.repeat(np.arange(len(ci)), nlay)
        starts = np.r_[0, np.cumsum(nlay)[:-1]]
        k = np.arange(nlay.sum()) - np.repeat(starts, nlay)
        nl = nlay[rep_i]
        frac_lo = k / nl
        frac_hi = (k + 1) / nl
        z_lo = base[rep_i] + frac_lo * d_c[rep_i]
        z_hi = base[rep_i] + frac_hi * d_c[rep_i]
        zc = 0.5 * (z_lo + z_hi) + 0.15 * cell   # sit slightly into the surface? no: above
        cx = lo[0] + (ci[rep_i] + 0.5) * cell
        cy = lo[1] + (cj[rep_i] + 0.5) * cell
        jx = (rng.random(len(cx)) - 0.5) * 0.5 * cell
        jy = (rng.random(len(cx)) - 0.5) * 0.5 * cell
        # top layer: rounded, slightly smaller
        is_top = k == nl - 1
        rh = np.where(is_top, rs * 0.95, rs)
        rv = np.maximum(0.5 * (z_hi - z_lo) + 0.25 * cell, 0.35 * cell)
        horiz_pts = np.stack([cx + jx, cy + jy], axis=1)
        P = horiz_pts[:, 0:1] * e1 + horiz_pts[:, 1:2] * e2 + zc[:, None] * u
        S = np.stack([rh, rh, rv], axis=1)
        # orientation: flat discs horizontal
        R = np.stack([np.tile(e1, (len(P), 1)), np.tile(e2, (len(P), 1)), np.tile(u, (len(P), 1))], axis=2)
        if np.linalg.det(R[0]) < 0:
            R[:, :, 0] *= -1
        Q = rotmat_to_quat(R)
        top_flags = is_top
    m = len(P)
    snow = make_cloud_like(cloud, m)
    if m:
        snow.xyz = P
        snow.scales = S
        snow.quats = Q
        snow.opacity = np.where(top_flags, 0.96, 0.92)
        col = np.asarray(snow_color, float)
        # subtle shading: lower layers slightly darker/bluer, top bright
        shade = np.where(top_flags, 1.0, 0.955)[:, None]
        var = (rng.random((m, 1)) - 0.5) * 0.025
        rgb = np.clip(col[None, :] * shade + var, 0, 1)
        if ground_scene > 0 and m:
            # shading and colour variation so the snow surface shows its form:
            # gentle directional hill-shade of the snow top, cool blue-grey in
            # hollows, and a faint sparkle from small crystal glints.
            Tn = np.where(snow_cells, top + depth, np.nan)
            Tf = np.where(snow_cells, top + depth, 0.0)
            Ts_, _ = _smooth_masked(Tf, snow_cells, 1.0)
            gyT, gxT = np.gradient(np.where(snow_cells, Ts_, 0.0), cell)
            lx, ly, lz = -0.45, -0.35, 0.82
            nn = np.sqrt(1.0 + gxT * gxT + gyT * gyT)
            lam = np.clip((-gxT * lx - gyT * ly + lz) / nn, 0.0, 1.0)
            lam0 = lz
            hs = np.clip(1.0 + HILLSHADE * (lam - lam0) / max(lam0, 1e-6), 0.85, 1.06)
            broad, _ = _smooth_masked(Tf, snow_cells, max(2.0, 0.05 * size / cell))
            hollow = np.clip((broad - Ts_) / max(0.25 * tmax, 1e-9), 0.0, 1.0)
            hollow = np.where(snow_cells, hollow, 0.0)
            ii, jj = ci[rep_i], cj[rep_i]
            wgt = ground_scene * np.where(top_flags, 1.0, 0.55)
            hs_s = 1.0 + wgt * (hs[ii, jj] - 1.0)
            # drifts facing the light are a touch brighter, lee sides slightly shaded
            hol = hollow[ii, jj] * wgt
            spark_n = value_noise_2d(horiz_pts / max(1.6 * cell, 1e-9), seed=seed + 23, octaves=1)
            spark = np.clip((spark_n - 0.62) / 0.2, 0.0, 1.0) * top_flags * ground_scene
            rgb = rgb * hs_s[:, None]
            bluegrey = np.array([0.70, 0.76, 0.88])
            hb = (HOLLOWS_BLUE * hol)[:, None]
            rgb = rgb * (1.0 - hb) + bluegrey[None, :] * hb
            rgb = rgb + (SPARKLE * spark)[:, None] * (1.0 - rgb)
            # slight cool tint overall on ground snow so it is not pure flat white
            rgb = np.clip(rgb, 0, 1)
        snow.f_dc = (rgb - 0.5) / SH_C0

    out = cloud.copy()

    # ---------------- vegetation under snow ----------------
    veg_info = {}
    if isinstance(vegetation, str):
        if vegetation not in ("auto", "none"):
            raise ValueError("'vegetation' must be 'auto', 'none' or a selection")
        if vegetation == "auto":
            hsv = rgb_to_hsv(cloud.rgb)
            veg = (hsv[:, 0] >= 55) & (hsv[:, 0] <= 170) & (hsv[:, 1] >= 0.10) & (hsv[:, 2] >= 0.08)
        else:
            veg = np.zeros(n, bool)
    else:
        veg = np.asarray(vegetation, bool)
    cover = amount if vegetation_cover is None else float(vegetation_cover)
    snow_top = np.where(snow_cells, top + depth, -np.inf)
    if veg.any() and cover > 0 and snow_cells.any():
        vi = np.nonzero(veg)[0]
        # distance (horizontal) from each vegetation splat to the snow blanket and
        # the snow-top height nearby
        snow_mask_f = snow_cells.astype(float)
        dist_to_snow, (ni, nj) = ndimage.distance_transform_edt(~snow_cells, return_indices=True)
        st_near = snow_top[ni, nj]
        # also: max snow top within a small radius (leaves beside a drift)
        rr = max(1, int(round(2.0 * cell / cell)))
        st_dil = ndimage.maximum_filter(np.where(snow_cells, snow_top, -np.inf), size=2 * rr + 3)
        gi = np.clip(ij_all[vi, 0], 0, shape[0] - 1)
        gj = np.clip(ij_all[vi, 1], 0, shape[1] - 1)
        near_d = dist_to_snow[gi, gj] * cell
        local_top = st_dil[gi, gj]
        hv = h[vi]
        reach = 3.0 * cell
        near = (near_d <= reach) & np.isfinite(local_top)
        band = max(1.5 * tmax, 2.0 * cell)
        # buried (below snow top): fully white; just above: dusting that fades
        w = np.clip((local_top - hv) / band + 0.15 + 0.75 * cover, 0, 1)
        w = np.where(near, w, 0.0) * np.clip(0.35 + 0.65 * cover, 0, 1)
        w = w * LEAF_WHITEN_SCALE
        # v9: restrict whitening to upward-facing leaf tops
        vs = solid & veg
        top_f = np.ones(len(vi))
        if vs.sum() >= 3:
            xv = x[vs]
            tree_v = cKDTree(xv[:, :2])
            hvi = h[vi]
            for k, nb in enumerate(tree_v.query_ball_point(x[vi][:, :2], LEAF_TOP_RADIUS * size)):
                if len(nb) < 3:
                    continue
                z_top = np.percentile(xv[nb] @ u, 95)
                top_f[k] = np.clip(1.0 - (z_top - hvi[k]) / (LEAF_TOP_MARGIN * size), 0.0, 1.0)
        w = w * top_f * (LEAF_TOP_STRENGTH[0] + LEAF_TOP_STRENGTH[1] * cover)
        col = np.asarray(snow_color, float)
        dc_rgb = 0.5 + SH_C0 * out.f_dc
        lum = dc_rgb @ np.array([0.2126, 0.7152, 0.0722])
        target = np.clip(col[None, :] * (0.80 + 0.25 * lum[:, None]), 0, 1)
        new = dc_rgb[vi] * (1 - w[:, None]) + target[vi] * w[:, None]
        dcv = out.f_dc
        dcv[vi] = (new - 0.5) / SH_C0
        out.f_dc = dcv
        if out.f_rest.shape[2]:
            rest = out.f_rest
            rest[vi] *= (1 - 0.9 * w)[:, None, None]
            out.f_rest = rest
        veg_info = {"vegetation_splats": int(veg.sum()),
                    "vegetation_whitened": int((w > 0.2).sum()),
                    "vegetation_buried": int((w > 0.8).sum())}

    # ---------------- spill cleanup ----------------
    # Snow that spilled down into pits below a rim (e.g. the ground below the pot
    # rim) is removed: snow
    # splats whose grid cell has a spill depth above SPILL_CLEANUP_FRAC of the
    # scene size are dropped. No dilation of the removal mask.
    spill_info = {"spill_cleanup": bool(spill_cleanup), "spill_removed": 0}
    if spill_cleanup and m:
        try:
            Lsp = _spill_level(np.where(valid, Hm, 0.0), valid)
            spill = np.where(valid, Lsp - Hm, 0.0)
            thr = SPILL_CLEANUP_FRAC * size
            bad = valid & (spill > thr)
            shz = np.stack([snow.xyz @ e1, snow.xyz @ e2], axis=1)
            sij = np.floor((shz - lo) / cell).astype(np.int64)
            sij[:, 0] = np.clip(sij[:, 0], 0, shape[0] - 1)
            sij[:, 1] = np.clip(sij[:, 1], 0, shape[1] - 1)
            drop = bad[sij[:, 0], sij[:, 1]]
            # v9: keep snow that sits on the soil top or the rim top. Snow whose
            # supporting surface is below the soil (below the soil, inner wall)
            # lies below the soil level; snow resting on the soil or rim is at or
            # above it. The soil level is measured per scene from the surface
            # height of the cells bordering the spill pits.
            flagged = int(drop.sum())
            soil_level = None
            if drop.any():
                ring = ndimage.binary_dilation(bad, iterations=1) & valid & ~bad
                if ring.any():
                    soil_level = float(np.percentile(Hm[ring], SOIL_LEVEL_PCTL))
                    sz = snow.xyz @ u
                    drop = drop & (sz < soil_level)
            if drop.any():
                snow = snow.subset(~drop)
            m = int(snow.n)
            spill_info.update({"spill_removed": int(drop.sum()), "spill_threshold": float(thr),
                               "spill_flagged": flagged, "spill_kept_above_soil": flagged - int(drop.sum())})
            if soil_level is not None:
                spill_info["soil_level"] = soil_level
        except Exception as exc:  # keep v7 behaviour if the cleanup fails
            spill_info["spill_cleanup"] = False
            spill_info["spill_cleanup_error"] = repr(exc)

    out.data = concat_clouds([out, snow]) if m else out.data
    prov = np.concatenate([np.arange(n), -np.ones(m, dtype=np.int64)])
    info = {"snow_splats_added": int(m), "snow_cells": int(snow_cells.sum()),
            "support_cells": int(support.sum()), "cell_size": cell,
            "max_thickness": float(tmax),
            "snow_depth_p50": float(np.median(depth[snow_cells])) if snow_cells.any() else 0.0,
            "snow_depth_max": float(depth.max()) if snow_cells.any() else 0.0,
            "source_index": prov}
    info.update(spill_info)
    info.update(veg_info)
    if __import__("os").environ.get("SNOW_DEBUG"):
        info["_dbg"] = dict(H=H, valid=valid, support=support, edge=edge, dist=dist, depth=depth, snow_cells=snow_cells, slope_cos=slope_cos, lo=lo, cell=cell, narrow=narrow)
    return out, info


# ------------------------------------------------------------------ clouds / fog
def _set_matte(cloud, rgb, opacity):
    cloud.f_dc = (np.asarray(rgb, float).reshape(-1, 3) - 0.5) / SH_C0
    cloud.opacity = opacity
    if cloud.f_rest.shape[2]:
        cloud.f_rest = np.zeros_like(cloud.f_rest)


def effect_clouds(cloud, count=6, up="+z", altitude=0.35, spread=1.6, size=0.22,
                  density=0.35, seed=0, color=(0.98, 0.98, 1.0), puffs=60):
    # Add volumetric clouds: clusters of soft, low-opacity, near-round Gaussians
    # in a band above the scene. altitude and size are fractions of the scene size;
    # spread is the horizontal extent as a multiple of the scene radius.
    count, puffs = int(count), int(puffs)
    if count < 1 or puffs < 4:
        raise ValueError("'count' must be >= 1 and 'puffs' >= 4")
    if not (0 < float(density) <= 1):
        raise ValueError("'density' must be in (0, 1]")
    u = up_vector(up)
    e1, e2 = horizontal_basis(u)
    x = cloud.xyz
    ss = scene_scale(x)
    ctr = np.median(x, axis=0)
    top = np.percentile(x @ u, 99.5)
    rng = np.random.default_rng(seed)
    P, S, O = [], [], []
    for ci in range(count):
        a = rng.uniform(0, 2 * np.pi)
        r = spread * 0.5 * ss * np.sqrt(rng.uniform(0.05, 1.0))
        c0 = ctr + r * (np.cos(a) * e1 + np.sin(a) * e2)
        c0 = c0 + u * (top - (ctr @ u) + float(altitude) * ss * rng.uniform(0.8, 1.25))
        cw = float(size) * ss * rng.uniform(0.7, 1.3)
        # puff centres: flattened ellipsoid, denser toward the middle
        g = rng.normal(size=(puffs, 3))
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        rad = rng.uniform(0, 1, size=(puffs, 1)) ** 0.6
        loc = g * rad
        pts = c0 + cw * (loc[:, 0:1] * e1 + loc[:, 1:2] * e2 + 0.38 * loc[:, 2:3] * u)
        P.append(pts)
        S.append(cw * rng.uniform(0.22, 0.42, size=puffs))
        # softer at the cloud edges
        edge = np.linalg.norm(loc, axis=1)
        O.append(float(density) * (1.0 - 0.6 * edge) * rng.uniform(0.7, 1.0, size=puffs))
    P, S, O = np.concatenate(P), np.concatenate(S), np.concatenate(O)
    cl = make_cloud_like(cloud, len(P))
    cl.xyz = P
    cl.scales = np.stack([S, S, S * 0.8], axis=1)
    q = np.zeros((len(P), 4)); q[:, 0] = 1
    cl.quats = q
    _set_matte(cl, np.tile(np.asarray(color, float), (len(P), 1)), np.clip(O, 0.01, 0.95))
    out = cloud.copy()
    out.data = concat_clouds([cloud, cl])
    prov = np.concatenate([np.arange(cloud.n), -np.ones(len(P), dtype=np.int64)])
    return out, {"cloud_splats_added": int(len(P)), "clouds": count, "source_index": prov}


def effect_fog(cloud, density=0.10, up="+z", height=0.5, extent=1.2, seed=0,
               color=(0.82, 0.85, 0.9), spacing=0.06, ground_hugging=True):
    # Add fog as a volume of faint, large Gaussians over the scene.
    # density 0..1 sets opacity per fog splat; height is the fog layer height as a
    # fraction of scene size; spacing is the fog splat spacing as a fraction of scene size.
    density = float(density)
    if not (0 < density <= 1):
        raise ValueError("'density' must be in (0, 1]")
    u = up_vector(up)
    e1, e2 = horizontal_basis(u)
    x = cloud.xyz
    ss = scene_scale(x)
    ctr = np.median(x, axis=0)
    base = np.percentile(x @ u, 1.0)
    rng = np.random.default_rng(seed)
    step = float(spacing) * ss
    if step <= 0:
        raise ValueError("'spacing' must be > 0")
    R = float(extent) * 0.5 * ss
    g = np.arange(-R, R + step, step)
    G1, G2, G3 = np.meshgrid(g, g, np.arange(0, float(height) * ss + step, step), indexing="ij")
    pts = np.stack([G1.ravel(), G2.ravel(), G3.ravel()], axis=1)
    pts = pts[(pts[:, 0] ** 2 + pts[:, 1] ** 2) <= R * R]
    pts = pts + (rng.random(pts.shape) - 0.5) * step * 0.7
    P = ctr + pts[:, 0:1] * e1 + pts[:, 1:2] * e2 + (base - ctr @ u + pts[:, 2:3]) * u
    hz = pts[:, 2] / max(float(height) * ss, 1e-9)
    fall = np.exp(-2.0 * hz) if ground_hugging else np.ones(len(pts))
    fg = make_cloud_like(cloud, len(P))
    fg.xyz = P
    s = 0.75 * step
    fg.scales = np.tile([s, s, s], (len(P), 1))
    q = np.zeros((len(P), 4)); q[:, 0] = 1
    fg.quats = q
    _set_matte(fg, np.tile(np.asarray(color, float), (len(P), 1)), np.clip(density * 0.35 * fall, 0.002, 0.9))
    out = cloud.copy()
    out.data = concat_clouds([cloud, fg])
    prov = np.concatenate([np.arange(cloud.n), -np.ones(len(P), dtype=np.int64)])
    return out, {"fog_splats_added": int(len(P)), "source_index": prov}

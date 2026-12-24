"""Preview renderers for before/after comparisons.

* cpu    - a pure NumPy + Numba EWA splat rasteriser (front-to-back alpha
           blending, proper 2D covariance projection, SH view-dependent
           colour). Good enough for comparisons and works everywhere.
* gsplat - the CUDA rasteriser from nerfstudio-project/gsplat (Apache-2.0),
           the intended main renderer for users with an NVIDIA GPU.
* auto   - gsplat if CUDA + gsplat are available, otherwise cpu.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geometry import quat_to_rotmat, scene_frame, up_vector
from .plyio import SH_C0

try:
    from numba import njit, prange

    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False

SH_C1 = 0.4886025119029199
SH_C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
SH_C3 = [
    -0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
    -0.4570457994644658, 1.445305721320277, -0.5900435899266435,
]


def eval_sh_rgb(cloud, dirs: np.ndarray) -> np.ndarray:
    """View-dependent colour (N,3) for unit view directions dirs (N,3). Clamped to >= 0."""
    deg = cloud.sh_degree
    result = SH_C0 * cloud.f_dc
    if deg > 0 and cloud.f_rest.shape[2] > 0:
        sh = cloud.f_rest  # (N, 3, K) channel-major
        x, y, z = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
        result = result - SH_C1 * y * sh[:, :, 0] + SH_C1 * z * sh[:, :, 1] - SH_C1 * x * sh[:, :, 2]
        if deg > 1 and sh.shape[2] >= 8:
            xx, yy, zz = x * x, y * y, z * z
            xy, yz, xz = x * y, y * z, x * z
            result = (
                result
                + SH_C2[0] * xy * sh[:, :, 3]
                + SH_C2[1] * yz * sh[:, :, 4]
                + SH_C2[2] * (2.0 * zz - xx - yy) * sh[:, :, 5]
                + SH_C2[3] * xz * sh[:, :, 6]
                + SH_C2[4] * (xx - yy) * sh[:, :, 7]
            )
            if deg > 2 and sh.shape[2] >= 15:
                result = (
                    result
                    + SH_C3[0] * y * (3.0 * xx - yy) * sh[:, :, 8]
                    + SH_C3[1] * xy * z * sh[:, :, 9]
                    + SH_C3[2] * y * (4.0 * zz - xx - yy) * sh[:, :, 10]
                    + SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh[:, :, 11]
                    + SH_C3[4] * x * (4.0 * zz - xx - yy) * sh[:, :, 12]
                    + SH_C3[5] * z * (xx - yy) * sh[:, :, 13]
                    + SH_C3[6] * x * (xx - 3.0 * yy) * sh[:, :, 14]
                )
    return np.clip(result + 0.5, 0.0, None)


@dataclass
class Camera:
    eye: np.ndarray
    target: np.ndarray
    up: np.ndarray
    fov_deg: float = 50.0  # vertical field of view
    width: int = 960
    height: int = 640
    ortho: bool = False
    ortho_height: float | None = None

    def matrices(self):
        eye = np.asarray(self.eye, float)
        fwd = np.asarray(self.target, float) - eye
        fwd /= np.linalg.norm(fwd)
        up = np.asarray(self.up, float)
        right = np.cross(fwd, up)
        if np.linalg.norm(right) < 1e-8:
            right = np.cross(fwd, np.array([1.0, 0.0, 0.0]))
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd], axis=0)  # world -> camera (x right, y down, z forward)
        t = -R @ eye
        fy = 0.5 * self.height / math.tan(math.radians(self.fov_deg) / 2)
        fx = fy
        return R, t, fx, fy, self.width / 2.0, self.height / 2.0


def auto_frame_bounds(cloud, pct=2.0, div=20, neighbour_radius=2.6, min_support=3):
    """Robust bounds of the whole edited scene, added effect splats included.

    Starts from the usual 2nd-98th percentile box, then grows it to include
    every splat that is *supported*: at least ``min_support`` splats (itself
    included) lie in its voxel neighbourhood. Sparse added content such as
    cloud puffs is kept because neighbouring puffs support it, while isolated
    far outliers (single splats or tiny stray groups) are ignored.
    Returns (lo, hi).
    """
    from scipy.spatial import cKDTree

    x = np.asarray(cloud.xyz, float) if hasattr(cloud, "xyz") else np.asarray(cloud, float)
    if len(x) == 0:
        raise ValueError("cannot frame an empty scene")
    lo0, hi0 = np.percentile(x, pct, axis=0), np.percentile(x, 100 - pct, axis=0)
    diag = float(np.linalg.norm(hi0 - lo0))
    if not np.isfinite(diag) or diag <= 0:
        return x.min(0), x.max(0)
    vs = diag / div
    org = x.min(0)
    keys, inv, cnt = np.unique(np.floor((x - org) / vs).astype(np.int64), axis=0,
                              return_inverse=True, return_counts=True)
    inv = inv.ravel()
    nb = cKDTree(keys.astype(float)).query_ball_point(keys.astype(float), neighbour_radius)
    support = np.array([cnt[b].sum() for b in nb])
    good = (support >= min_support)[inv]
    if not good.any():
        return lo0, hi0
    xs = x[good]
    return np.minimum(lo0, xs.min(0)), np.maximum(hi0, xs.max(0))


def orbit_camera(cloud, azimuth_deg=35.0, elevation_deg=18.0, up="+z", width=960, height=640,
                 fov_deg=50.0, distance_scale=1.0, target=None, frame_cloud=None,
                 auto_frame=False) -> Camera:
    """A camera on an orbit around the scene. The orbit is fitted to frame_cloud (default: cloud).

    With auto_frame=True the camera instead fits the robust auto-frame bounds of
    ``cloud`` (the edited scene, added effect splats included, far outliers ignored)
    and is pulled back just far enough that every corner of that box is inside
    the image, so added clouds above or beside the scene are not cropped.
    """
    u = up_vector(up)
    if auto_frame:
        lo, hi = auto_frame_bounds(cloud)
        center = 0.5 * (lo + hi)
        a = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ha = np.cross(u, a); ha /= np.linalg.norm(ha)
        hb = np.cross(u, ha)
        tgt = center if target is None else np.asarray(target, float)
        az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
        d = math.cos(el) * (math.cos(az) * ha + math.sin(az) * hb) + math.sin(el) * u
        aspect = width / height
        vfov = math.radians(fov_deg)
        hfov = 2 * math.atan(math.tan(vfov / 2) * aspect)
        tv, th = math.tan(vfov / 2), math.tan(hfov / 2)
        fwd = -d
        right = np.cross(fwd, u)
        if np.linalg.norm(right) < 1e-8:
            right = np.cross(fwd, np.array([1.0, 0.0, 0.0]))
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        corners = np.array([[cx, cy, cz] for cx in (lo[0], hi[0]) for cy in (lo[1], hi[1])
                            for cz in (lo[2], hi[2])]) - tgt
        # eye = tgt + d*dist; depth of a corner = dist - corner.d ; need |lateral| <= depth*tan
        cd = corners @ d
        need = cd + np.maximum(np.abs(corners @ right) / th, np.abs(corners @ down) / tv)
        dist = float(need.max()) * 1.04 * distance_scale
        dist = max(dist, float(cd.max()) * 1.05)
        return Camera(eye=tgt + d * dist, target=tgt, up=u, fov_deg=fov_deg, width=width, height=height)
    fc = frame_cloud if frame_cloud is not None else cloud
    center, radius, u, ha, hb = scene_frame(fc.xyz, u)
    tgt = center if target is None else np.asarray(target, float)
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    d = math.cos(el) * (math.cos(az) * ha + math.sin(az) * hb) + math.sin(el) * u
    aspect = width / height
    vfov = math.radians(fov_deg)
    hfov = 2 * math.atan(math.tan(vfov / 2) * aspect)
    dist = radius / math.sin(min(vfov, hfov) / 2) * 1.02 * distance_scale
    return Camera(eye=tgt + d * dist, target=tgt, up=u, fov_deg=fov_deg, width=width, height=height)


def project_gaussians(cloud, cam: Camera, min_opacity=1 / 255):
    """Project Gaussians to screen. Returns dict of arrays for the visible subset, sorted front to back."""
    R, t, fx, fy, cx, cy = cam.matrices()
    xyz = cloud.xyz
    pc = xyz @ R.T + t
    z = pc[:, 2]
    op = cloud.opacity
    near = 0.002 * max(np.linalg.norm(np.asarray(cam.eye) - np.asarray(cam.target)), 1e-6)
    vis = (z > near) & (op >= min_opacity)
    idx = np.nonzero(vis)[0]
    pc = pc[idx]
    z = pc[:, 2]
    u = fx * pc[:, 0] / z + cx
    v = fy * pc[:, 1] / z + cy

    Rm = quat_to_rotmat(cloud.quats[idx])
    s3 = cloud.scales[idx]
    M = Rm * s3[:, None, :]
    cov = M @ np.transpose(M, (0, 2, 1))
    cov_c = R @ cov @ R.T
    J = np.zeros((len(idx), 2, 3))
    J[:, 0, 0] = fx / z
    J[:, 0, 2] = -fx * pc[:, 0] / (z * z)
    J[:, 1, 1] = fy / z
    J[:, 1, 2] = -fy * pc[:, 1] / (z * z)
    cov2 = J @ cov_c @ np.transpose(J, (0, 2, 1))
    cov2[:, 0, 0] += 0.3
    cov2[:, 1, 1] += 0.3
    a, b, c = cov2[:, 0, 0], cov2[:, 0, 1], cov2[:, 1, 1]
    det = a * c - b * b
    ok = det > 0
    det = np.where(ok, det, 1.0)
    conic = np.stack([c / det, -b / det, a / det], axis=1)
    mid = 0.5 * (a + c)
    lam = mid + np.sqrt(np.maximum(mid * mid - det, 0.0))
    radius = np.ceil(3.0 * np.sqrt(np.maximum(lam, 0.0)))

    dirs = xyz[idx] - np.asarray(cam.eye, float)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
    sub = cloud.subset(idx)
    rgb = eval_sh_rgb(sub, dirs)
    o = op[idx]

    on = ok & (u + radius >= 0) & (u - radius < cam.width) & (v + radius >= 0) & (v - radius < cam.height)
    order = np.argsort(z[on], kind="stable")
    return dict(
        u=u[on][order].astype(np.float32),
        v=v[on][order].astype(np.float32),
        conic=conic[on][order].astype(np.float32),
        radius=radius[on][order].astype(np.float32),
        rgb=rgb[on][order].astype(np.float32),
        opacity=o[on][order].astype(np.float32),
        index=idx[on][order],
    )


if HAVE_NUMBA:

    @njit(cache=True, parallel=True, fastmath=True)
    def _raster_rows(u, v, conic, radius, rgb, opacity, W, H, bg, tile_rows):
        out = np.empty((H, W, 3), np.float32)
        n = u.shape[0]
        ntiles = (H + tile_rows - 1) // tile_rows
        for t in prange(ntiles):
            y0 = t * tile_rows
            y1 = min(H, y0 + tile_rows)
            T = np.ones((y1 - y0, W), np.float32)
            C = np.zeros((y1 - y0, W, 3), np.float32)
            done = np.zeros((y1 - y0, W), np.bool_)
            remaining = (y1 - y0) * W
            for i in range(n):
                if remaining == 0:
                    break
                r = radius[i]
                if v[i] + r < y0 or v[i] - r >= y1:
                    continue
                x0 = max(0, int(math.floor(u[i] - r)))
                x1 = min(W - 1, int(math.ceil(u[i] + r)))
                yy0 = max(y0, int(math.floor(v[i] - r)))
                yy1 = min(y1 - 1, int(math.ceil(v[i] + r)))
                A, B, Cc = conic[i, 0], conic[i, 1], conic[i, 2]
                for yy in range(yy0, yy1 + 1):
                    dy = yy + 0.5 - v[i]
                    ly = yy - y0
                    for xx in range(x0, x1 + 1):
                        if done[ly, xx]:
                            continue
                        dx = xx + 0.5 - u[i]
                        power = -0.5 * (A * dx * dx + Cc * dy * dy) - B * dx * dy
                        if power > 0.0:
                            continue
                        alpha = opacity[i] * math.exp(power)
                        if alpha < 1.0 / 255.0:
                            continue
                        if alpha > 0.99:
                            alpha = 0.99
                        w = alpha * T[ly, xx]
                        C[ly, xx, 0] += w * rgb[i, 0]
                        C[ly, xx, 1] += w * rgb[i, 1]
                        C[ly, xx, 2] += w * rgb[i, 2]
                        T[ly, xx] *= 1.0 - alpha
                        if T[ly, xx] < 1e-3:
                            done[ly, xx] = True
                            remaining -= 1
            for yy in range(y0, y1):
                ly = yy - y0
                for xx in range(W):
                    for ch in range(3):
                        out[yy, xx, ch] = C[ly, xx, ch] + T[ly, xx] * bg[ch]
        return out


def render_cpu(cloud, cam: Camera, background=(1.0, 1.0, 1.0)):
    if not HAVE_NUMBA:
        raise RuntimeError("CPU renderer needs numba (pip install numba)")
    p = project_gaussians(cloud, cam)
    bg = np.asarray(background, np.float32)
    img = _raster_rows(p["u"], p["v"], p["conic"], p["radius"], p["rgb"], p["opacity"],
                       cam.width, cam.height, bg, 16)
    img = np.clip(img, 0, 1)
    return (img * 255 + 0.5).astype(np.uint8)


def gsplat_available() -> bool:
    try:
        import torch  # noqa
        import gsplat  # noqa

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def render_gsplat(cloud, cam: Camera, background=(1.0, 1.0, 1.0)):
    """CUDA render through gsplat. Needs torch + gsplat installed and an NVIDIA GPU."""
    import torch
    from gsplat import rasterization

    dev = "cuda"
    R, t, fx, fy, cx, cy = cam.matrices()
    view = np.eye(4)
    view[:3, :3] = R
    view[:3, 3] = t
    means = torch.tensor(cloud.xyz, dtype=torch.float32, device=dev)
    quats = torch.tensor(cloud.quats, dtype=torch.float32, device=dev)
    scales = torch.tensor(cloud.scales, dtype=torch.float32, device=dev)
    opac = torch.tensor(cloud.opacity, dtype=torch.float32, device=dev)
    k = cloud.f_rest.shape[2]
    sh = np.concatenate([cloud.f_dc[:, :, None], cloud.f_rest], axis=2)  # (N,3,K+1)
    colors = torch.tensor(np.transpose(sh, (0, 2, 1)).copy(), dtype=torch.float32, device=dev)
    vm = torch.tensor(view, dtype=torch.float32, device=dev)[None]
    K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
    bg = torch.tensor(background, dtype=torch.float32, device=dev)[None]
    out, alpha, _ = rasterization(means, quats, scales, opac, colors, vm, K, cam.width, cam.height,
                                  sh_degree=cloud.sh_degree if k > 0 else 0, backgrounds=bg)
    img = out[0].clamp(0, 1).cpu().numpy()
    return (img * 255 + 0.5).astype(np.uint8)


def render(cloud, cam: Camera, background=(1.0, 1.0, 1.0), backend="auto"):
    """Render and return (uint8 image, backend_used)."""
    if backend not in ("auto", "cpu", "gsplat"):
        raise ValueError("backend must be auto, cpu or gsplat")
    if backend == "gsplat" or (backend == "auto" and gsplat_available()):
        return render_gsplat(cloud, cam, background), "gsplat"
    return render_cpu(cloud, cam, background), "cpu"


def save_png(img: np.ndarray, path: str):
    import os

    from PIL import Image

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(img).save(path)

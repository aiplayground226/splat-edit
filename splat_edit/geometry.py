"""Geometry helpers: up axis, rotations, covariances, splat normals, scene scale."""
from __future__ import annotations

import numpy as np

UP_VECTORS = {
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
}


def up_from_comments(comments) -> str | None:
    """Read e.g. 'Vertical Axis: z' (nerfstudio) from PLY header comments."""
    for c in comments or []:
        cl = str(c).lower()
        if "vertical axis" in cl and ":" in cl:
            v = cl.split(":", 1)[1].strip()
            if v in ("x", "y", "z"):
                return "+" + v
            if v in UP_VECTORS:
                return v
    return None


def up_vector(up: str) -> np.ndarray:
    if up not in UP_VECTORS:
        raise ValueError(f"up must be one of {sorted(UP_VECTORS)}, got {up!r}")
    return np.array(UP_VECTORS[up], dtype=np.float64)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """(N,4) wxyz -> (N,3,3)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((q.shape[0], 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """(N,3,3) -> (N,4) wxyz (Shepperd's method, vectorised)."""
    R = np.asarray(R, dtype=np.float64)
    n = R.shape[0]
    q = np.empty((n, 4))
    m00, m11, m22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    tr = m00 + m11 + m22
    c0 = tr > 0
    c1 = (~c0) & (m00 >= m11) & (m00 >= m22)
    c2 = (~c0) & (~c1) & (m11 >= m22)
    c3 = (~c0) & (~c1) & (~c2)
    if c0.any():
        s = np.sqrt(tr[c0] + 1.0) * 2
        q[c0, 0] = 0.25 * s
        q[c0, 1] = (R[c0, 2, 1] - R[c0, 1, 2]) / s
        q[c0, 2] = (R[c0, 0, 2] - R[c0, 2, 0]) / s
        q[c0, 3] = (R[c0, 1, 0] - R[c0, 0, 1]) / s
    if c1.any():
        s = np.sqrt(1.0 + m00[c1] - m11[c1] - m22[c1]) * 2
        q[c1, 0] = (R[c1, 2, 1] - R[c1, 1, 2]) / s
        q[c1, 1] = 0.25 * s
        q[c1, 2] = (R[c1, 0, 1] + R[c1, 1, 0]) / s
        q[c1, 3] = (R[c1, 0, 2] + R[c1, 2, 0]) / s
    if c2.any():
        s = np.sqrt(1.0 + m11[c2] - m00[c2] - m22[c2]) * 2
        q[c2, 0] = (R[c2, 0, 2] - R[c2, 2, 0]) / s
        q[c2, 1] = (R[c2, 0, 1] + R[c2, 1, 0]) / s
        q[c2, 2] = 0.25 * s
        q[c2, 3] = (R[c2, 1, 2] + R[c2, 2, 1]) / s
    if c3.any():
        s = np.sqrt(1.0 + m22[c3] - m00[c3] - m11[c3]) * 2
        q[c3, 0] = (R[c3, 1, 0] - R[c3, 0, 1]) / s
        q[c3, 1] = (R[c3, 0, 2] + R[c3, 2, 0]) / s
        q[c3, 2] = (R[c3, 1, 2] + R[c3, 2, 1]) / s
        q[c3, 3] = 0.25 * s
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 0] < 0] *= -1
    return q


def axis_angle_to_rotmat(axis, degrees: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    t = np.radians(degrees)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)


def covariances(cloud) -> np.ndarray:
    """World-space 3D covariance matrices (N,3,3)."""
    R = quat_to_rotmat(cloud.quats)
    s = cloud.scales
    M = R * s[:, None, :]  # R @ diag(s)
    return M @ np.transpose(M, (0, 2, 1))


def splat_normals(cloud) -> np.ndarray:
    """Unit normal of each Gaussian = its shortest principal axis (N,3). Sign is arbitrary."""
    R = quat_to_rotmat(cloud.quats)
    k = np.argmin(cloud.scales, axis=1)
    return R[np.arange(R.shape[0]), :, k]


def robust_bounds(xyz: np.ndarray, pct: float = 1.0):
    lo = np.percentile(xyz, pct, axis=0)
    hi = np.percentile(xyz, 100 - pct, axis=0)
    return lo, hi


def scene_scale(xyz: np.ndarray) -> float:
    """Robust scene diameter (1st..99th percentile box diagonal)."""
    lo, hi = robust_bounds(xyz)
    return float(np.linalg.norm(hi - lo))


def scene_frame(xyz: np.ndarray, up: np.ndarray):
    """Centre, radius and horizontal basis used for automatic camera placement.

    Returns (center, radius, up, horiz_a, horiz_b) where radius is half the
    robust bounding-box diagonal.
    """
    lo, hi = robust_bounds(xyz, 2.0)
    center = 0.5 * (lo + hi)
    radius = 0.5 * float(np.linalg.norm(hi - lo))
    a = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    ha = np.cross(up, a)
    ha /= np.linalg.norm(ha)
    hb = np.cross(up, ha)
    return center, radius, up, ha, hb

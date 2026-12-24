#!/usr/bin/env python3
"""Build the street-corner sample splat from CC0 Poly Haven meshes.

Surface-samples the meshes into small, flat, surface-aligned Gaussians with
colours taken from the meshes' diffuse textures, and writes a standard 3DGS PLY
(z up, SH degree 0). This is a synthetic splat made from meshes, not a
photo-trained capture; it exists to test scene-aware snow on a thin lamp post.

Usage: python tools/make_street_sample.py <street_lamp_01 dir> <modular_street_seating dir> <out.ply>
"""
import os
import sys

import numpy as np
import trimesh
from PIL import Image
from plyfile import PlyData, PlyElement

SH_C0 = 0.28209479177387814


def scene_meshes(path, keep=None):
    s = trimesh.load(path)
    out = []
    for node in s.graph.nodes_geometry:
        T, gname = s.graph[node]
        if keep is not None and node not in keep:
            continue
        m = s.geometry[gname].copy()
        m.apply_transform(T)
        out.append((node, m))
    return out


def yup_to_zup(m):
    R = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    m.apply_transform(R)
    return m


def sample_mesh(mesh, spacing, rng):
    area = mesh.area
    n = max(8, int(area / (spacing ** 2) * 1.15))
    pts, fid = trimesh.sample.sample_surface(mesh, n, seed=int(rng.integers(1 << 30)))
    nrm = mesh.face_normals[fid]
    cols = np.full((len(pts), 3), 0.5)
    vis = mesh.visual
    if hasattr(vis, "uv") and vis.uv is not None and getattr(vis.material, "baseColorTexture", None) is not None \
            or (hasattr(vis, "material") and getattr(vis.material, "image", None) is not None):
        img = getattr(vis.material, "baseColorTexture", None) or vis.material.image
        img = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0
        # barycentric -> uv
        tri = mesh.triangles[fid]
        bc = trimesh.triangles.points_to_barycentric(tri, pts)
        uv = (mesh.visual.uv[mesh.faces[fid]] * bc[:, :, None]).sum(1)
        h, w = img.shape[:2]
        u = np.mod(uv[:, 0], 1.0)
        v = np.mod(uv[:, 1], 1.0)
        cols = img[np.clip(((1 - v) * (h - 1)).astype(int), 0, h - 1), np.clip((u * (w - 1)).astype(int), 0, w - 1)]
    elif hasattr(vis, "face_colors"):
        cols = vis.face_colors[fid][:, :3] / 255.0
    return pts, nrm, cols


def frame_quat(normals):
    n = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    a = np.tile([1.0, 0, 0], (len(n), 1))
    a[np.abs(n[:, 0]) > 0.9] = [0, 1.0, 0]
    t1 = np.cross(n, a); t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(n, t1)
    R = np.stack([t1, t2, n], axis=2)
    # rotmat -> quat (wxyz)
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R).as_quat()  # xyzw
    return np.concatenate([q[:, 3:4], q[:, :3]], axis=1)


def main():
    lamp_dir, seat_dir, out = sys.argv[1:4]
    rng = np.random.default_rng(7)
    spacing = 0.012  # metres
    parts = []  # (pts, nrm, cols, kind)

    # ground: 8 m x 8 m pavement, z = 0
    g = 4.0
    verts = np.array([[-g, -g, 0], [g, -g, 0], [g, g, 0], [-g, g, 0]], float)
    ground = trimesh.Trimesh(verts, [[0, 1, 2], [0, 2, 3]], process=False)

    lamp = [yup_to_zup(m) for _, m in scene_meshes(os.path.join(lamp_dir, "street_lamp_01_1k.gltf"))]
    lamp_all = trimesh.util.concatenate(lamp)
    lamp_all.apply_translation([-0.6, 1.6, -lamp_all.bounds[0, 2]])

    bench_nodes = {"seat", "seat_back", "arm_rest_01", "arm_rest_02", "back_support_l", "back_support_r",
                   "legs_single", "legs_double", "crossbar"}
    bench = [yup_to_zup(m) for _, m in scene_meshes(os.path.join(seat_dir, "modular_street_seating_1k.gltf"), bench_nodes)]
    bench_all = trimesh.util.concatenate(bench)
    b = bench_all.bounds
    bench_all.apply_translation([-(b[0, 0] + b[1, 0]) / 2 + 1.6, 0.9, -b[0, 2]])
    # turn the bench to face the lamp side
    bench_all.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 0, 1], point=[1.6, 0.9, 0]))

    P, N, C = [], [], []
    for mesh, kind in ((ground, "ground"), (lamp_all, "lamp"), (bench_all, "bench")):
        p, n, c = sample_mesh(mesh, spacing, rng)
        if kind == "ground":
            # procedural paving: light grey slabs with darker joints, slight noise
            slab = 0.6
            fx = np.abs((p[:, 0] / slab) - np.round(p[:, 0] / slab)) * slab
            fy = np.abs((p[:, 1] / slab) - np.round(p[:, 1] / slab)) * slab
            joint = (fx < 0.012) | (fy < 0.012)
            base = 0.50 + 0.05 * rng.standard_normal(len(p))
            c = np.stack([base * 1.0, base * 0.99, base * 0.96], 1)
            c[joint] *= 0.62
            c = np.clip(c, 0, 1)
            n = np.tile([0, 0, 1.0], (len(p), 1))
        P.append(p); N.append(n); C.append(c)
        print(kind, len(p))
    P, N, C = np.concatenate(P), np.concatenate(N), np.concatenate(C)
    # small positional jitter is not applied: keep surfaces crisp
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    data = np.zeros(len(P), dtype=[(k, "<f4") for k in names])
    data["x"], data["y"], data["z"] = P.T
    dc = (C - 0.5) / SH_C0
    data["f_dc_0"], data["f_dc_1"], data["f_dc_2"] = dc.T
    op = 0.95
    data["opacity"] = np.log(op / (1 - op))
    s_t = spacing * 0.75
    data["scale_0"] = np.log(s_t); data["scale_1"] = np.log(s_t); data["scale_2"] = np.log(s_t * 0.18)
    q = frame_quat(N)
    for i in range(4):
        data[f"rot_{i}"] = q[:, i]
    el = PlyElement.describe(data, "vertex")
    PlyData([el], text=False, byte_order="<",
            comments=["Synthetic splat sampled from CC0 Poly Haven meshes (street_lamp_01, modular_street_seating)",
                      "Vertical Axis: z"]).write(out)
    print("wrote", out, len(P))


if __name__ == "__main__":
    main()

"""Lossless reader/writer for standard 3D Gaussian Splatting PLY files.

The standard (INRIA / graphdeco) layout stores one vertex per Gaussian with
properties x y z [nx ny nz] f_dc_0..2 [f_rest_*] opacity scale_0..2 rot_0..3.
Values are stored raw: scales are log-scales, opacity is a logit, rotations are
(w, x, y, z) quaternions (not necessarily normalised), colours are SH
coefficients.

This module keeps every property exactly as stored (same names, same order,
same dtype), plus header comments and any extra elements, so a load/save
round trip is bit-exact for the vertex data.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
from plyfile import PlyData, PlyElement

SH_C0 = 0.28209479177387814


@dataclass
class GaussianCloud:
    """A splat cloud. ``data`` is a structured numpy array with the file's vertex properties."""

    data: np.ndarray
    comments: list = field(default_factory=list)
    extra_elements: list = field(default_factory=list)  # non-vertex PlyElements, kept as-is
    text: bool = False
    byte_order: str = "<"
    obj_info: list = field(default_factory=list)

    # ---------- basic access ----------
    @property
    def n(self) -> int:
        return int(self.data.shape[0])

    @property
    def names(self) -> list:
        return list(self.data.dtype.names)

    def has(self, *props: str) -> bool:
        return all(p in self.data.dtype.names for p in props)

    def col(self, name: str) -> np.ndarray:
        return self.data[name]

    def cols(self, names) -> np.ndarray:
        return np.stack([self.data[n] for n in names], axis=1)

    def set_cols(self, names, values: np.ndarray) -> None:
        values = np.asarray(values)
        for i, n in enumerate(names):
            self.data[n] = values[:, i].astype(self.data.dtype[n])

    @property
    def xyz(self) -> np.ndarray:
        return self.cols(["x", "y", "z"]).astype(np.float64)

    @xyz.setter
    def xyz(self, v):
        self.set_cols(["x", "y", "z"], v)

    @property
    def log_scales(self) -> np.ndarray:
        return self.cols(["scale_0", "scale_1", "scale_2"]).astype(np.float64)

    @property
    def scales(self) -> np.ndarray:
        return np.exp(self.log_scales)

    @scales.setter
    def scales(self, v):
        v = np.maximum(np.asarray(v, dtype=np.float64), 1e-12)
        self.set_cols(["scale_0", "scale_1", "scale_2"], np.log(v))

    @property
    def quats(self) -> np.ndarray:
        """Rotations as (N, 4) wxyz, normalised."""
        q = self.cols(["rot_0", "rot_1", "rot_2", "rot_3"]).astype(np.float64)
        nrm = np.linalg.norm(q, axis=1, keepdims=True)
        nrm[nrm == 0] = 1.0
        return q / nrm

    @quats.setter
    def quats(self, q):
        self.set_cols(["rot_0", "rot_1", "rot_2", "rot_3"], q)

    @property
    def opacity_logit(self) -> np.ndarray:
        return self.data["opacity"].astype(np.float64)

    @property
    def opacity(self) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.opacity_logit))

    @opacity.setter
    def opacity(self, a):
        a = np.clip(np.asarray(a, dtype=np.float64), 1e-6, 1 - 1e-6)
        self.data["opacity"] = np.log(a / (1 - a)).astype(self.data.dtype["opacity"])

    @property
    def f_dc(self) -> np.ndarray:
        return self.cols(["f_dc_0", "f_dc_1", "f_dc_2"]).astype(np.float64)

    @f_dc.setter
    def f_dc(self, v):
        self.set_cols(["f_dc_0", "f_dc_1", "f_dc_2"], v)

    @property
    def rest_names(self) -> list:
        names = [n for n in self.names if n.startswith("f_rest_")]
        return sorted(names, key=lambda s: int(s.split("_")[-1]))

    @property
    def sh_degree(self) -> int:
        k = len(self.rest_names) // 3
        return int(round(np.sqrt(k + 1))) - 1

    @property
    def f_rest(self) -> np.ndarray:
        """Higher SH coefficients as (N, 3, K): channel-major, as stored in the file."""
        names = self.rest_names
        if not names:
            return np.zeros((self.n, 3, 0))
        arr = self.cols(names).astype(np.float64)
        k = len(names) // 3
        return arr.reshape(self.n, 3, k)

    @f_rest.setter
    def f_rest(self, v):
        names = self.rest_names
        if names:
            self.set_cols(names, np.asarray(v).reshape(self.n, -1))

    @property
    def rgb(self) -> np.ndarray:
        """Base (view-independent) colour from the DC term, clipped to [0, 1]."""
        return np.clip(0.5 + SH_C0 * self.f_dc, 0.0, 1.0)

    # ---------- subsetting / combining ----------
    def subset(self, mask_or_idx) -> "GaussianCloud":
        return GaussianCloud(
            data=self.data[mask_or_idx].copy(),
            comments=list(self.comments),
            extra_elements=list(self.extra_elements),
            text=self.text,
            byte_order=self.byte_order,
            obj_info=list(self.obj_info),
        )

    def copy(self) -> "GaussianCloud":
        return self.subset(slice(None))


def load_ply(path: str) -> GaussianCloud:
    ply = PlyData.read(path)
    if "vertex" not in [e.name for e in ply.elements]:
        raise ValueError(f"{path}: no 'vertex' element")
    v = ply["vertex"].data
    names = v.dtype.names
    for req in ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "rot_0"):
        if req not in names:
            raise ValueError(
                f"{path}: not a 3DGS PLY (missing '{req}'). Compressed/other PLY variants are not supported in v1."
            )
    extra = [e for e in ply.elements if e.name != "vertex"]
    bo = "<" if ply.byte_order == "<" else ">"
    return GaussianCloud(
        data=v.copy(),
        comments=list(ply.comments),
        extra_elements=extra,
        text=bool(ply.text),
        byte_order=bo,
        obj_info=list(ply.obj_info),
    )


def save_ply(cloud: GaussianCloud, path: str) -> None:
    data = cloud.data
    if cloud.byte_order == ">" and not cloud.text:
        data = data.byteswap().view(data.dtype.newbyteorder(">"))
    el = PlyElement.describe(data, "vertex")
    ply = PlyData(
        [el] + list(cloud.extra_elements),
        text=cloud.text,
        byte_order=cloud.byte_order,
        comments=list(cloud.comments),
        obj_info=list(cloud.obj_info),
    )
    tmp = path + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(tmp, "wb") as f:
        ply.write(f)
    os.replace(tmp, path)


def make_cloud_like(template: GaussianCloud, n: int) -> GaussianCloud:
    """An empty cloud with the same property layout as ``template``."""
    data = np.zeros(n, dtype=template.data.dtype)
    if "rot_0" in data.dtype.names:
        data["rot_0"] = 1.0
    return GaussianCloud(
        data=data,
        comments=list(template.comments),
        text=template.text,
        byte_order=template.byte_order,
    )


def concat_clouds(clouds: list) -> np.ndarray:
    base = clouds[0]
    for c in clouds[1:]:
        if c.data.dtype != base.data.dtype:
            raise ValueError("cannot merge clouds with different property layouts")
    return np.concatenate([c.data for c in clouds])

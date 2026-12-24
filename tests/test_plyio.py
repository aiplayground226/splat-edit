import filecmp

import numpy as np
import pytest

from conftest import SAMPLES
from splat_edit.plyio import load_ply, save_ply


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_roundtrip_byte_identical(name, tmp_path):
    src = SAMPLES[name]
    cloud = load_ply(src)
    dst = tmp_path / f"{name}_copy.ply"
    save_ply(cloud, str(dst))
    assert filecmp.cmp(src, str(dst), shallow=False), "load/save changed the file bytes"
    again = load_ply(str(dst))
    assert again.n == cloud.n
    assert again.names == cloud.names
    assert again.comments == cloud.comments
    save_ply(again, str(tmp_path / "again.ply"))
    assert filecmp.cmp(str(dst), str(tmp_path / "again.ply"), shallow=False)


def test_subset_and_copy(plant):
    m = np.zeros(plant.n, bool)
    m[::3] = True
    sub = plant.subset(m)
    assert sub.n == int(m.sum())
    assert np.array_equal(sub.xyz, plant.xyz[m])
    cp = plant.copy()
    x = cp.xyz.copy()
    x[:, 0] += 1.0
    cp.xyz = x
    assert not np.array_equal(cp.xyz, plant.xyz), "copy must be independent"

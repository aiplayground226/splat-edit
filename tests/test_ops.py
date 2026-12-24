import numpy as np
import pytest

from conftest import SAMPLES
from splat_edit import ops
from splat_edit.plyio import load_ply, save_ply
from splat_edit.selection import evaluate_selection


def _half(cloud):
    return evaluate_selection(cloud, {"type": "height", "max": 0.5})


def test_delete_and_keep(street):
    m = _half(street)
    d, info = ops.op_delete(street, m)
    k, _ = ops.op_keep(street, m)
    assert d.n == street.n - int(m.sum()) and k.n == int(m.sum())
    assert np.array_equal(info["source_index"], np.nonzero(~m)[0])
    assert np.array_equal(d.xyz, street.xyz[~m])


def test_recolor_only_selection(street):
    m = _half(street)
    out, _ = ops.op_recolor(street, m, color=[1.0, 0.0, 0.0], strength=1.0)
    assert np.array_equal(out.data[~m], street.data[~m])
    assert not np.array_equal(out.f_dc[m], street.f_dc[m])
    rgb = out.rgb[m]
    assert np.all(rgb[:, 0] >= rgb[:, 1] - 1e-6) and np.all(rgb[:, 0] >= rgb[:, 2] - 1e-6)
    same, _ = ops.op_recolor(street, m, color=[1.0, 0.0, 0.0], strength=0.0)
    assert np.allclose(same.f_dc, street.f_dc)


def test_hue_shift_roundtrip(plant):
    m = np.ones(plant.n, bool)
    a, _ = ops.op_hue_shift(plant, m, degrees=90)
    b, _ = ops.op_hue_shift(a, m, degrees=270)
    assert not np.allclose(a.rgb, plant.rgb)
    assert np.allclose(b.rgb, plant.rgb, atol=1e-4)


def test_transform_translate_and_scale(street):
    m = _half(street)
    out, _ = ops.op_transform(street, m, translate=[1.0, 2.0, 3.0])
    assert np.allclose(out.xyz[m], street.xyz[m] + [1.0, 2.0, 3.0])
    assert np.array_equal(out.xyz[~m], street.xyz[~m])
    sc, _ = ops.op_transform(street, np.ones(street.n, bool), scale=2.0)
    assert np.allclose(sc.scales, street.scales * 2.0, rtol=1e-5)
    c = street.xyz.mean(0)
    assert np.allclose(sc.xyz - c, (street.xyz - c) * 2.0, atol=1e-6)


def test_duplicate(street):
    m = _half(street)
    out, info = ops.op_duplicate(street, m, translate=[0, 0, 5.0])
    k = int(m.sum())
    assert out.n == street.n + k
    assert np.array_equal(out.xyz[: street.n], street.xyz)
    assert np.allclose(out.xyz[street.n :], street.xyz[m] + [0, 0, 5.0])
    assert np.array_equal(info["source_index"][street.n :], np.nonzero(m)[0])


def test_merge(street, tmp_path):
    p = tmp_path / "plant.ply"
    save_ply(load_ply(SAMPLES["plant"]), str(p))
    plant = load_ply(str(p))
    out, info = ops.op_merge(street, other_path=str(p))
    assert out.n == street.n + plant.n
    assert (info["source_index"][street.n :] == -1).all()


def test_opacity(street):
    m = _half(street)
    out, _ = ops.op_opacity(street, m, multiply=0.5)
    assert np.allclose(out.opacity[m], street.opacity[m] * 0.5, atol=1e-6)
    assert np.array_equal(out.opacity[~m], street.opacity[~m])
    st, _ = ops.op_opacity(street, m, set=0.3)
    assert np.allclose(st.opacity[m], 0.3, atol=1e-6)
    with pytest.raises(ValueError):
        ops.op_opacity(street, m, multiply=0.5, set=0.3)


def test_clean_removes_low_opacity_and_floaters(street):
    noisy = street.copy()
    o = noisy.opacity.copy()
    o[:50] = 0.001
    noisy.opacity = o
    x = noisy.xyz.copy()
    x[100:103] += [500.0, 500.0, 500.0]
    noisy.xyz = x
    out, info = ops.op_clean(noisy)
    assert info["removed"] >= 50
    assert (out.opacity >= 0.02).all()
    assert np.linalg.norm(out.xyz - street.xyz.mean(0), axis=1).max() < 100
    assert len(info["source_index"]) == out.n


def test_effects_add_splats_with_provenance(street):
    from splat_edit.effects import effect_clouds, effect_fog
    cl, info = effect_clouds(street)
    assert info["cloud_splats_added"] == 360 and cl.n == street.n + 360
    assert (info["source_index"][street.n :] == -1).all()
    fg, info = effect_fog(street)
    assert fg.n == street.n + info["fog_splats_added"] > street.n
    assert np.array_equal(cl.xyz[: street.n], street.xyz)

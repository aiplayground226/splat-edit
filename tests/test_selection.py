import numpy as np
import pytest

from splat_edit.selection import evaluate_selection


def test_all_and_none(plant):
    assert evaluate_selection(plant, None).all()
    assert evaluate_selection(plant, "all").all()


def test_box_sphere_plane(plant):
    x = plant.xyz
    c = np.median(x, axis=0)
    box = evaluate_selection(plant, {"type": "box", "min": (c - 0.05).tolist(), "max": (c + 0.05).tolist()})
    expect = np.all((x >= c - 0.05) & (x <= c + 0.05), axis=1)
    assert np.array_equal(box, expect) and 0 < box.sum() < plant.n
    sph = evaluate_selection(plant, {"type": "sphere", "center": c.tolist(), "radius": 0.1})
    assert np.array_equal(sph, np.linalg.norm(x - c, axis=1) <= 0.1)
    above = evaluate_selection(plant, {"type": "plane", "point": c.tolist(), "normal": [0, 0, 1]})
    below = evaluate_selection(plant, {"type": "plane", "point": c.tolist(), "normal": [0, 0, 1], "side": "below"})
    assert np.array_equal(above, ~below)


def test_height_and_opacity(street):
    top = evaluate_selection(street, {"type": "height", "min": 0.6})
    assert 0 < top.sum() < street.n
    h = street.xyz[:, 2]
    assert h[top].min() > h[~top].max() - 1e-9
    solid = evaluate_selection(street, {"type": "opacity", "min": 0.5})
    assert np.array_equal(solid, street.opacity >= 0.5)


def test_boolean_combinations(street):
    a = {"type": "height", "min": 0.5}
    b = {"type": "opacity", "min": 0.5}
    ma, mb = evaluate_selection(street, a), evaluate_selection(street, b)
    assert np.array_equal(evaluate_selection(street, {"and": [a, b]}), ma & mb)
    assert np.array_equal(evaluate_selection(street, [a, b]), ma & mb)
    assert np.array_equal(evaluate_selection(street, {"or": [a, b]}), ma | mb)
    assert np.array_equal(evaluate_selection(street, {"not": a}), ~ma)


def test_color_and_facing(street):
    m = evaluate_selection(street, {"type": "color", "rgb": [0.5, 0.3, 0.2], "tolerance": 0.3})
    assert m.dtype == bool and m.shape == (street.n,)
    up = evaluate_selection(street, {"type": "facing", "direction": "up", "max_angle": 30})
    assert 0 < up.sum() < street.n


def test_bad_selection_raises(plant):
    with pytest.raises(ValueError):
        evaluate_selection(plant, {"type": "nonsense"})
    with pytest.raises(ValueError):
        evaluate_selection(plant, {"type": "box", "min": [0, 0, 0]})


def test_height_relative_does_not_shadow_builtin_max(plant):
    """Regression: relative height used to crash because the 'max' argument shadowed max()."""
    from splat_edit.selection import heights, select_height
    band = evaluate_selection(plant, {"type": "height", "min": 0.2, "max": 0.8, "relative": True})
    h = heights(plant, "+z")
    h0, h1 = np.percentile(h, 0.5), np.percentile(h, 99.5)
    rel = (h - h0) / max(h1 - h0, 1e-12)
    assert np.array_equal(band, (rel >= 0.2) & (rel <= 0.8))
    assert 0 < band.sum() < plant.n
    # one-sided relative bands, and the internal name max_h gives the same mask
    top = evaluate_selection(plant, {"type": "height", "min": 0.9, "relative": True})
    assert np.array_equal(top, rel >= 0.9)
    assert np.array_equal(select_height(plant, max_h=0.5, relative=True),
                          evaluate_selection(plant, {"type": "height", "max": 0.5, "relative": True}))
    with pytest.raises(ValueError):
        evaluate_selection(plant, {"type": "height", "relative": True})

import numpy as np

from splat_edit.effects import effect_clouds
from splat_edit.render import auto_frame_bounds, orbit_camera


def _project(cam, pts):
    R, t, fx, fy, cx, cy = cam.matrices()
    pc = pts @ R.T + t
    return fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy


def test_auto_frame_includes_clouds_and_ignores_outliers(street):
    cl, _ = effect_clouds(street)
    clouds = cl.xyz[street.n :]
    lo, hi = auto_frame_bounds(cl)
    assert np.all(clouds.min(0) >= lo - 1e-9) and np.all(clouds.max(0) <= hi + 1e-9)
    cam = orbit_camera(cl, auto_frame=True)
    u, v = _project(cam, clouds)
    assert (u >= 0).all() and (u < cam.width).all() and (v >= 0).all() and (v < cam.height).all()
    # the old input framing crops the clouds
    cam0 = orbit_camera(cl, frame_cloud=street)
    _, v0 = _project(cam0, clouds)
    assert (v0 < 0).any()
    rng = np.random.default_rng(0)
    far = np.median(street.xyz, 0) + rng.uniform(-1, 1, (30, 3)) * 300.0
    lo2, hi2 = auto_frame_bounds(np.concatenate([cl.xyz, far]))
    assert np.allclose(lo2, lo) and np.allclose(hi2, hi)


def test_auto_frame_plant_clouds(plant):
    cl, _ = effect_clouds(plant)
    lo, hi = auto_frame_bounds(cl)
    c = cl.xyz[plant.n :]
    assert np.all(c.min(0) >= lo - 1e-9) and np.all(c.max(0) <= hi + 1e-9)

import numpy as np
import pytest

import splat_edit.checks as checks
from splat_edit.checks import find_thin_parts, shape_check, thin_parts_check
from splat_edit.effects import effect_snow

BENCH_PARTS = (92, 224, 226)


def test_single_thin_parts_check_definition():
    src = open(checks.__file__).read()
    assert src.count("\ndef thin_parts_check(") == 1


def _widen(cloud, idx, direction=None):
    """Push the splats idx away from their centre sideways (double the width)."""
    out = cloud.copy()
    x = out.xyz.copy()
    c = x[idx].mean(0)
    v = x[idx] - c
    if direction is None:
        v[:, 2] = 0.0  # horizontal
    else:
        v = np.outer(v @ direction, direction)
    x[idx] = x[idx] + v
    out.xyz = x
    return out


@pytest.fixture(scope="module")
def street_snow(street):
    out, info = effect_snow(street, amount=0.4)
    return out, info["source_index"]


def test_identity_passes(street):
    prov = np.arange(street.n)
    assert thin_parts_check(street, street, prov)["flagged"] == 0
    assert shape_check(street, street, prov)["clusters_flagged"] == 0


def test_street_snow_bench_flags_clear(street, street_snow):
    out, prov = street_snow
    tp = thin_parts_check(street, out, prov)
    by_id = {p["part"]: p for p in tp["parts"]}
    for pid in BENCH_PARTS:
        assert pid in by_id
        assert by_id[pid]["status"] == "ok", by_id[pid]
    assert tp["flagged"] == 0 and tp["passed"]
    assert shape_check(street, out, prov)["clusters_flagged"] == 0


def test_real_deformation_is_flagged(street, street_snow):
    out, prov = street_snow
    labels, _ = find_thin_parts(street, linearity=0.5)
    # widen the lamp pole (part 217) sideways
    pole = np.nonzero(labels == 217)[0]
    d = _widen(out, pole)
    tp = thin_parts_check(street, d, prov)
    by_id = {p["part"]: p for p in tp["parts"]}
    assert by_id[217]["status"] == "FLAG" and tp["flagged"] >= 1
    # widen bench part 92 within its plane: thin-part and shape checks both flag it
    bench = np.nonzero(labels == 92)[0]
    _, _, vt = np.linalg.svd(street.xyz[bench] - street.xyz[bench].mean(0), full_matrices=False)
    d = _widen(out, bench, vt[1])
    tp = thin_parts_check(street, d, prov)
    assert {p["part"]: p for p in tp["parts"]}[92]["status"] == "FLAG"
    assert shape_check(street, d, prov)["clusters_flagged"] >= 1


def test_added_splats_alone_never_flag(street, street_snow):
    out, prov = street_snow
    d = out.copy()
    x = d.xyz.copy()
    added = prov < 0
    x[added] = x[added] * 1.5  # scatter the added snow widely
    d.xyz = x
    assert thin_parts_check(street, d, prov)["flagged"] == 0
    assert shape_check(street, d, prov)["clusters_flagged"] == 0

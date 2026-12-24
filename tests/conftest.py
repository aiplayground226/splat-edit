import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SAMPLES = {
    "plant": os.path.join(ROOT, "samples", "dxgl_potted_plant.ply"),
    "street": os.path.join(ROOT, "samples", "street_corner_synthetic.ply"),
}


@pytest.fixture(scope="session")
def plant():
    from splat_edit.plyio import load_ply
    return load_ply(SAMPLES["plant"])


@pytest.fixture(scope="session")
def street():
    from splat_edit.plyio import load_ply
    return load_ply(SAMPLES["street"])

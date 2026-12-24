import json

import numpy as np
import pytest

from conftest import SAMPLES
from splat_edit.plyio import load_ply
from splat_edit.recipe import RecipeError, load_recipe, run_recipe, validate_recipe


def good():
    return {"input": SAMPLES["street"], "output": "out.ply",
            "steps": [{"op": "recolor", "color": [1, 0, 0], "select": {"type": "height", "max": 0.5}}]}


def test_valid_recipe():
    assert validate_recipe(good()) is True


@pytest.mark.parametrize("mutate, msg", [
    (lambda r: r.pop("input"), "input"),
    (lambda r: r.pop("output"), "output"),
    (lambda r: r.update(steps=[]), "steps"),
    (lambda r: r.update(bogus=1), "unknown recipe key"),
    (lambda r: r.update(up="up"), "up"),
    (lambda r: r["steps"].append({"op": "explode"}), "unknown op"),
    (lambda r: r["steps"].append({"op": "snow", "ammount": 0.5}), "unknown keys"),
    (lambda r: r["steps"].append({"op": "save"}), "missing"),
    (lambda r: r["steps"].append({"op": "opacity", "multiply": 0.5, "set": 0.2}), "exactly one"),
    (lambda r: r["steps"].append({"op": "render", "path": "x.png", "frame": "everything"}), "frame"),
])
def test_invalid_recipes(mutate, msg):
    r = good()
    mutate(r)
    with pytest.raises(RecipeError) as e:
        validate_recipe(r)
    assert msg in str(e.value)


def test_save_step_allows_missing_output():
    r = good()
    r.pop("output")
    r["steps"].append({"op": "save", "path": "x.ply"})
    assert validate_recipe(r)


def test_load_recipe_bad_json(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not json")
    with pytest.raises(RecipeError):
        load_recipe(str(p))


def test_run_recipe_end_to_end(tmp_path):
    r = good()
    r["output"] = str(tmp_path / "out.ply")
    r["steps"].append({"op": "render", "path": str(tmp_path / "auto.png"), "frame": "auto",
                       "width": 160, "height": 120, "backend": "cpu"})
    rep = run_recipe(r, str(tmp_path), log=lambda m: None)
    out = load_ply(str(tmp_path / "out.ply"))
    src = load_ply(SAMPLES["street"])
    assert out.n == src.n
    assert (tmp_path / "auto.png").exists()
    assert rep["steps"][1]["frame"] == "auto"
    assert "thin_parts_check" in rep

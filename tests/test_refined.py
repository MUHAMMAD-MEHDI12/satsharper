"""Conservative reconstruction tests independent of network and model weights."""

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio

import geoastra as ga
from geoastra import engine, model


def test_refined_strip_boundaries_match_full_scene(monkeypatch):
    x = np.random.default_rng(2).uniform(.002, .5, (4, 153, 52)).astype("float32")
    x[:, 58:68, 15:22] = 0
    x[:, 125, 21] = 0
    out = ga.super_resolve(x, refine=True)
    assert np.isfinite(out).all() and out.min() >= 0
    np.testing.assert_allclose(engine.block_mean(out), x, atol=2e-7)
    assert np.array_equal(out[0] == 0, (x[0] == 0).repeat(4, 0).repeat(4, 1))
    monkeypatch.setattr(engine, "STRIP", 1024)
    np.testing.assert_allclose(out, ga.super_resolve(x, refine=True), atol=3e-7)


def test_refined_back_projection_uses_signed_errors():
    x = np.random.default_rng(4).uniform(.10, .35, (4, 40, 80)).astype("float32")
    c = engine.cubic(x, correct=False)
    delta = x - engine.block_mean(c)
    assert delta.min() < 0 < delta.max()
    projected = engine.cubic(delta, correct=False, valid=np.ones(x.shape[1:], bool))
    expected = engine.keep_measured_values(c + projected, x)
    np.testing.assert_allclose(ga.super_resolve(x, refine=True), expected, atol=1e-7)
    assert not np.allclose(expected, ga.super_resolve(x))


def test_balanced_suppresses_flat_region_noise_and_bounds_residuals():
    x = np.random.default_rng(32).uniform(.1, .5, (4, 72, 34)).astype("float32")
    x[:, :20] = 0.25
    x[:, 47:53, :4] = 0
    texture = np.tile([-.09, .09], (4, 72 * 4, 34 * 2)).astype("float32")
    ai = engine.keep_measured_values(texture, x)
    base = ga.super_resolve(x, refine=True)
    result = engine._refined(x, ai.copy())
    np.testing.assert_allclose(result[:, :48], .25, atol=1e-7)
    assert (abs(result - base) <= engine.AI_SHARE * abs(ai - base) + 1e-7).all()
    assert np.max(abs(result - base)) > .001
    np.testing.assert_allclose(engine.block_mean(result), x, atol=2e-7)


def test_new_presets_and_reference_baseline(tmp_path, monkeypatch):
    from test_detail import scene
    src = tmp_path / "source.tif"
    scene(src)
    m = ga.Map(folder=tmp_path)
    assert m.method.value == "refined" and m.unc.disabled
    m.use_image(src)
    m.run()
    assert m.audit["checks"]["passed"]
    assert "cpu" in m.audit["reduced_resolution"]
    assert "residual" in m.audit["source_and_method"]["Method"]
    with rasterio.open(ga.sharpen(src)) as path, rasterio.open(m.files["sharp"]) as saved:
        np.testing.assert_array_equal(path.read(), saved.read())
    m.method.value = "opensr_balanced"
    assert not m.unc.disabled
    torch = pytest.importorskip("torch")
    pytest.importorskip("opensr_model")

    def fake(steps, **kwargs):
        assert steps == 3
        def predict(tile):
            return torch.nn.functional.interpolate(tile, scale_factor=4, mode="nearest")
        predict.device_name = "cpu"
        return predict

    monkeypatch.setattr(model, "load_model", fake)
    paths = m.run(validate=True)
    info = json.loads(Path(paths["manifest"]).read_text())
    assert info["source_and_method"]["AI_residual_cap"] == engine.AI_SHARE
    assert info["checks"]["passed"]
    m._review()
    assert "Error vs constrained bicubic" in m.quality.value

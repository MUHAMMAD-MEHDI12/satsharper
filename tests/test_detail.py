"""Input geometry and exported samples must stay consistent for every preset."""
import base64
import io
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import rasterio
from rasterio.transform import Affine
from rasterio.warp import transform

import geoastra as ga
from geoastra import core, model

GRID = Affine(9.99967045929003, 0, -9414236.0353, 0, -10.000352926679112, 4231387.25065)


def scene(path):
    dn = np.random.default_rng(63).integers(10, 6500, (4, 83, 67), dtype="uint16")
    dn[:, 0, :] = 0
    dn[:, 8, 9] = 1
    dn[:, 32, 31] = 65535
    core.save_tif(path, dn.astype("float32") / 10000, "EPSG:3857", GRID, core.NAMES)
    return dn


def verify(path, dn):
    with rasterio.open(path) as f:
        assert f.crs.to_epsg() == 3857
        assert f.transform == GRID * Affine.scale(0.25)
        sub = f.read().reshape(4, 83, 4, 67, 4)
        assert np.array_equal(sub.sum((2, 4)), dn.astype("int64") * 16)
        assert np.array_equal(sub.min((2, 4)) == 0, dn == 0)


def test_saved_integer_means_and_masks(tmp_path):
    source = tmp_path / "sample.tif"
    dn = scene(source)
    verify(ga.sharpen(source), dn)
    m = ga.Map(folder=tmp_path)
    m.use_image(source)
    paths = m.run(validate=False)
    verify(paths["sharp"], dn)
    m.compare("10 m")
    m.inspect_button.value = True
    x, y = GRID * (65.5, 80.5)
    lon, lat = transform("EPSG:3857", "EPSG:4326", [x], [y])
    m._inspect(type="click", coordinates=(lat[0], lon[0]))
    assert "Full detail" in m.readout.value
    src = m.readout.value.split("data:image/png;base64,")[1].split('"')[0]
    pair = np.array(Image.open(io.BytesIO(base64.b64decode(src))))
    assert pair.shape == (168, 340, 4)
    assert (pair[:, 168:172, 3] == 0).all()
    assert m.audit["checks"]["corner_shift_m"] == 0
    m.clear()


def test_grid_tolerance_and_shared_source_limits():
    core.validate_grid("EPSG:3857", GRID, local=True)
    for t in (GRID, Affine(9.98, 0, 0, 0, -10, 0), Affine(10, 0.0001, 0, 0, -10, 0)):
        with pytest.raises(ValueError):
            core.validate_grid("EPSG:3857", t, local=t != GRID)
    x = np.ones((4, 10, 20), dtype="float32")
    x[:, 0] = 0
    x[0, 1:] *= np.arange(20) + 1
    x[1, 1:] *= np.arange(20) + 35
    lo, hi = core.stretch_of(x)
    assert np.all(hi > lo) and lo[1] > hi[0] and lo[0] > 0


def test_presets_and_progress(monkeypatch, tmp_path):
    calls, steps = [], []

    class Wrapper:
        def register_forward_hook(self, hook):
            self.hook = hook
            return SimpleNamespace(remove=lambda: setattr(self, "hook", None))

    class FakeNet:
        model = SimpleNamespace(model=Wrapper())

        def __call__(self, x, **kw):
            calls.append(kw)
            for _ in range(kw["sampling_steps"]):
                self.model.model.hook(None, None, None)
            return x

    net = FakeNet()
    monkeypatch.setattr(model, "_network", lambda: (net, "cpu"))
    import importlib.metadata
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "test")
    for name, sampler, n in [("opensr", "dpm_solver++", 3), ("opensr_detail", "ddim", 100)]:
        predict, info = model.resolve(name, denoising=lambda i, total: steps.append((i, total)))
        assert predict(42) == 42 and net.model.model.hook is None
        assert steps[-1] == (n, n)
        assert calls[-1] == dict(sampler=sampler, sampling_steps=n, spectral_correction="back_projection")
        assert str(n) + " steps" in info["Sampler"]


def test_detail_selection_is_explicit():
    m = ga.Map(method="opensr_detail")
    assert m.method.value == "opensr_detail" and not m.proxy.value
    assert "100 steps" in m.hint.value
    m.method.value = "cpu"
    assert m.proxy.value and m.unc.disabled
    with pytest.raises(ValueError):
        ga.Map(method="typo")

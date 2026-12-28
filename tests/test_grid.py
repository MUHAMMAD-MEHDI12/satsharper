"""One-metre grid export is a reversible copy of each band, including masked pixels."""

import asyncio
from pathlib import Path
from threading import Event

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window

import GeoAstra as ga
from geoastra import grid
from test_geoastra import Source


def scene(path, *, mask=False, transform=Affine(10, 0, 430000, 0, -10, 3480000)):
    raw = np.arange(4 * 35 * 47, dtype="uint16").reshape(4, 35, 47)
    raw[1, 10, 21] = 0
    with rasterio.open(path, "w", driver="GTiff", width=47, height=35, count=4,
                       crs="EPSG:32643", transform=transform, nodata=0, dtype="uint16") as dst:
        dst.descriptions = ("red", "green", "blue", "nir")
        dst.units = ("reflectance",) * 4
        dst.scales = (0.0001, 0.0002, 0.0001, 0.0001)
        dst.offsets = (-0.1, 0, 0, 0)
        dst.update_tags(DATE="2026-09-08", SCENE="test")
        dst.update_tags(1, wavelength="665 nm")
        dst.write(raw)
        if mask:
            shared = np.full((35, 47), 255, dtype="uint8")
            shared[23:, 30:38] = 0
            dst.write_mask(shared)
    return path


@pytest.mark.parametrize("mask", [True, False])
def test_preserves_raw_samples_masks_and_georeferencing(tmp_path, mask):
    path = scene(tmp_path / "source.tif", mask=mask)
    out = ga.export_1m(path)
    with rasterio.open(path) as src, rasterio.open(out) as dst:
        assert (dst.width, dst.height) == (470, 350)
        assert src.bounds == dst.bounds and src.crs == dst.crs
        assert dst.res == (1, 1) and dst.transform == src.transform * Affine.scale(0.1)
        assert dst.tags()["GEOASTRA_SOURCE_SPACING_M"] == "10"
        assert dst.tags()["DATE"] == src.tags()["DATE"]
        assert dst.tags(1)["wavelength"] == "665 nm"
        assert dst.units == src.units and dst.descriptions == src.descriptions
        assert dst.nodata == src.nodata and dst.scales == src.scales and dst.offsets == src.offsets
        np.testing.assert_array_equal(dst.read(), src.read().repeat(10, 1).repeat(10, 2))
        np.testing.assert_array_equal(dst.read_masks(), src.read_masks().repeat(10, 1).repeat(10, 2))
        assert ga.verify_1m(src, out)["passed"] and not src.closed
    assert not Path(out + ".msk").exists()
    assert "repeated 10 m" in ga.open_image(out).label


def test_recheck_catches_equal_mean_tampering_and_mask_edits(tmp_path):
    src = scene(tmp_path / "source.tif", mask=True)
    out = ga.export_1m(src)
    with rasterio.open(out, "r+") as dst:
        win = Window(60, 20, 2, 1)
        samples = dst.read(1, window=win)
        samples[0, 0] += 1
        samples[0, 1] -= 1
        dst.write(samples, indexes=1, window=win)
        dst.write_mask(np.zeros((1, 1), dtype="uint8"), window=Window(100, 100, 1, 1))
    report = ga.verify_1m(src, out)
    assert not report["passed"] and report["value_mismatches"] == 2 and report["mask_mismatches"] == 4
    with rasterio.open(out, "r+") as dst:
        dst.transform *= Affine.translation(1, 0)
    assert not ga.verify_1m(src, out)["grid_match"]


def test_protects_original_existing_and_failed_exports(tmp_path, monkeypatch):
    src = scene(tmp_path / "source.tif")
    original = src.read_bytes()
    with pytest.raises(FileExistsError):
        ga.export_1m(src, src)
    assert src.read_bytes() == original
    bad = scene(tmp_path / "other.tif", transform=Affine(2.5, 0, 430000, 0, -2.5, 3480000))
    out = tmp_path / "grid.tif"
    with pytest.raises(ValueError, match="10 m"):
        ga.export_1m(bad, out)
    monkeypatch.setattr(grid, "_check", lambda *_: {"passed": False})
    with pytest.raises(ValueError, match="verified GeoTIFF"):
        ga.export_1m(src, out)
    assert not out.exists()


def test_map_keeps_both_exports_and_original_float_values(tmp_path):
    m = ga.Map(source=Source(), folder=tmp_path)
    assert m.grid_button.disabled
    m.set_box(36.4, 74.55, 0.5)
    m.find_images("2026-09-01", "2026-09-12")
    original = m.image("original")
    first = m.export_1m()
    assert m.grid_1m == first and m.grid_1m_checks["passed"] and not m.files
    paths = m.run()
    assert m.grid_1m == first and m.view.value == "Slider"
    after = m.export_1m(tmp_path / "new.tif")
    assert m.view.value == "Slider" and m.files == paths and m.verify()["checks"]["passed"]
    with rasterio.open(paths["sharp"]) as sharp:
        assert sharp.res == (2.5, 2.5)
    expected = np.asarray(original).repeat(10, 1).repeat(10, 2)
    for file in (first, after):
        with rasterio.open(file) as ds:
            assert ds.dtypes[0] == "float32"
            np.testing.assert_array_equal(ds.read(), expected)
            np.testing.assert_array_equal(ds.read_masks() != 0, np.isfinite(expected))
    m.clear()
    assert m.grid_1m is None and m.grid_button.disabled and Path(first).exists()
    assert Path(paths["sharp"]).exists()


def test_button_can_stop_and_retry(tmp_path, monkeypatch):
    started, release, stopped = Event(), Event(), Event()
    write = grid._write

    def delayed(*args):
        started.set()
        release.wait(3)
        try:
            write(*args)
        finally:
            stopped.set()

    async def exercise():
        m = ga.Map(source=Source(), folder=tmp_path)
        m.set_box(36.4, 74.55, 0.5)
        m.find_images("2026-09-01", "2026-09-12")
        monkeypatch.setattr(grid, "_write", delayed)
        m.grid_button.click()
        assert await asyncio.to_thread(started.wait, 3)
        assert m.grid_button.disabled
        m.stop.click()
        release.set()
        assert await asyncio.to_thread(stopped.wait, 3)
        assert not m.grid_button.disabled and m.grid_1m is None
        monkeypatch.setattr(grid, "_write", write)
        m.grid_button.click()
        await m.wait()
        assert not m.grid_button.disabled and m.grid_1m_checks["passed"]
        assert "1 m grid verified" in m.grid_result.value
        assert list(tmp_path.glob("*.tif")) == [Path(m.grid_1m)]
        assert not m._statuses

    asyncio.run(exercise())

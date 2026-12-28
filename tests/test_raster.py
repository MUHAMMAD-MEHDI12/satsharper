"""Offline checks of GeoAstra's public Python API and notebook jobs."""
import asyncio
import threading

import geopandas as gpd
import ipyleaflet as L
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window
from shapely.geometry import Point

import GeoAstra
import geoastra
from geoastra.jobs import Job
from test_geoastra import AREA, Source


@pytest.fixture
def scene(tmp_path):
    path = tmp_path / "scaled.tif"
    a = np.arange(12, dtype="int16").reshape(2, 2, 3)
    a[1, 1, 1] = -99
    with rasterio.open(path, "w", driver="GTiff", width=3, height=2, count=2, crs=4326,
                       transform=from_origin(85, 28, 0.1, 0.1), dtype="int16", nodata=-99) as dst:
        dst.write(a)
        dst.scales = (0.1, 0.01)
        dst.offsets = (0, -0.04)
        dst.descriptions = ("red", "nir")
        dst.units = ("reflectance", "reflectance")
        dst.update_tags(DATE="2026-09-07")
    return path


def test_units_masks_and_interoperability(scene, tmp_path):
    with rasterio.open(scene) as src:
        im = GeoAstra.open_image(src)
        assert not src.closed
    assert GeoAstra.image() is im and geoastra.image() is im
    df = GeoAstra.bands()
    assert isinstance(df, pd.DataFrame)
    assert df.band.tolist() == ["red", "nir"] and "Near-infrared" in df.meaning[1]
    assert df.valid.tolist() == [6, 5] and df.date[0] == "2026-09-07"
    assert df["min"][0] == 0 and df["mean"][0] == pytest.approx(0.25)
    assert np.asarray(im).shape == (2, 2, 3)
    red, nir = GeoAstra.to_numpy(1), im.to_numpy("NIR")
    assert np.isnan(nir[1, 1]) and nir[0, 0] == pytest.approx(0.02)
    assert (np.asarray(im) * 2)[0, 1, 2] == pytest.approx(1.0)
    red[0, 0] = 9
    assert im.to_numpy("red")[0, 0] == 0
    with pytest.raises(ValueError, match="band number"):
        im.to_numpy("swir")
    with pytest.raises(ValueError, match="rows"):
        im.with_data(nir[:1], "ndvi")
    derived = im.with_data(nir - im.to_numpy("red"), "difference")
    path = derived.to_geotiff(tmp_path / "diff.tif")
    copy = GeoAstra.open_image(path)
    assert copy.names == ("difference",) and copy.crs == im.crs and copy.transform == im.transform
    assert copy.date == im.date
    np.testing.assert_allclose(np.asarray(copy), np.asarray(derived), equal_nan=True)


def test_points_and_window(scene):
    im = GeoAstra.open_image(scene, window=Window(1, 0, 2, 2))
    points = gpd.GeoDataFrame({"id": [5, 6, 7]}, index=[4, 3, 2], crs=4326,
                              geometry=[Point(85.15, 27.95), Point(85.15, 27.85), Point(85.05, 27.95)]).to_crs(32645)
    sampled = im.sample_points(points)
    assert sampled.crs == points.crs and sampled.index.equals(points.index) and "red" not in points
    assert sampled.red.loc[4] == pytest.approx(0.1) and sampled.red.loc[3] == pytest.approx(0.4)
    assert sampled.nir.isna().tolist() == [False, True, True]
    assert im.sample(27.95, 85.15)["red"] == pytest.approx(sampled.red.loc[4])
    assert np.isnan(im.sample(0, 0)["red"])
    assert np.allclose(GeoAstra.read_vector(points.geometry).total_bounds, points.to_crs(4326).total_bounds)


def test_display_and_inspection(scene):
    m = GeoAstra.show(scene, band="nir")
    assert isinstance(m, L.Map)
    m._interaction_callbacks(type="click", coordinates=(27.95, 85.15))
    assert "0.1000" in m.controls[-1].widget.value and "0.0300" in m.controls[-1].widget.value
    m._interaction_callbacks(type="click", coordinates=(27.85, 85.15))
    assert "No data" in m.controls[-1].widget.value
    m._interaction_callbacks(type="click", coordinates=(1, 1))
    assert "No valid" in m.controls[-1].widget.value
    target = L.Map()
    layer = GeoAstra.image().add_to(target, name="scene")
    assert layer in target.layers and layer.name == "scene"
    assert isinstance(GeoAstra.show(), L.Map)


def test_map_and_estimate(tmp_path):
    m = GeoAstra.Map(source=Source(), folder=tmp_path)
    assert GeoAstra.show() is m
    gdf = gpd.GeoDataFrame(geometry=[AREA], crs=4326)
    m.add_vector(gdf)
    m.find_images("2026-09-01", "2026-09-11")
    before = GeoAstra.image()
    assert before.names == ("red", "green", "blue", "nir") and np.isnan(np.asarray(before)[:, 0, 0]).all()
    assert m.bands().equals(GeoAstra.bands())
    m.run()
    after = m.image()
    assert after.shape[1] == 4 * before.shape[1] and after.units[0] == "reflectance"
    np.testing.assert_allclose(GeoAstra.to_numpy("red", side="left"), m.to_numpy("red", side="original"))
    m.inspect_button.value = True
    m.map.set_trait("bounds", ((36.39, 74.53), (36.41, 74.57)))
    m._inspect(type="click", coordinates=(36.4, 74.549))
    assert "10 m original" in m.readout.value and "2026-09-05" in m.readout.value
    m.swipe.position = 0.25
    m._inspect(type="click", coordinates=(36.4, 74.549))
    assert "2.5 m estimate" in m.readout.value and "nir" in m.readout.value
    m.compare("Hide")
    m._inspect(type="click", coordinates=(36.4, 74.549))
    assert "show an image" in m.readout.value
    with pytest.raises(ValueError, match="show an image"):
        m.image()


def test_cancel_retry_and_background_cpu(tmp_path):
    main = threading.get_ident()
    started, release = threading.Event(), threading.Event()

    class Slow(Source):
        calls = 0

        def find(self, *args):
            assert threading.get_ident() != main
            self.calls += 1
            if self.calls == 1:
                started.set()
                release.wait(5)
            elif self.calls == 2:
                raise ValueError("test connection failure")
            return super().find(*args)

        def fetch(self, *args):
            assert threading.get_ident() != main
            return super().fetch(*args)

    async def exercise():
        m = GeoAstra.Map(source=Slow(), folder=tmp_path)
        m.set_box(36.4, 74.55, 0.5)
        m.find.click()
        assert await asyncio.to_thread(started.wait, 2)
        assert m.busy_row.layout.display == ""
        m.stop.click()
        assert not m._statuses
        release.set()
        await asyncio.sleep(0.02)
        assert m._now is None and not m.images
        m.find.click()
        await m.wait()
        assert "test connection failure" in m.msg.value
        m.find.click()
        await m.wait()
        assert m._now and "2026-09-05" in m.msg.value
        m.go.click()
        assert m.go.disabled and m._job.task
        await m.wait()
        assert not m.go.disabled and m.audit["checks"]["passed"]
        assert not m._statuses and m.view.value == "Slider"

    asyncio.run(exercise())


def test_timeout_prevents_late_publish():
    release = threading.Event()
    errors, results = [], []

    async def exercise():
        job = Job(lambda _: None, errors.append)
        await job.start("Test", lambda notify: release.wait(2), results.append, timeout=0.02)
        release.set()
        assert "timed out" in str(errors[0]) and job.task is None
        await job.start("Retry", lambda notify: 42, results.append)
        assert results == [42]

    asyncio.run(exercise())

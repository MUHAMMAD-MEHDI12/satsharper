"""Pixel interpretation, SWIR acquisition, reference checks and grid comparison."""

import asyncio
from threading import Event

import geopandas as gpd
import numpy as np
import pytest
from rasterio.transform import Affine, from_origin
from shapely.geometry import Point

import GeoAstra as ga
from geoastra import inspector
from geoastra.sources import OpenData, calibration
from test_geoastra import Source
from test_quality import CRS, T, raster


class WithSwir(Source):
    calls = 0

    def fetch_swir(self, image_id, crs, t, shape):
        self.calls += 1
        return np.full(shape, 0.42, dtype="float32")


def make_map(tmp_path, source):
    m = ga.Map(source=source, folder=tmp_path)
    m.set_box(36.4, 74.55, 0.5)
    m.find_images("2026-09-01", "2026-09-12")
    return m


def sample_image():
    # Two likely built-up pixels, vegetation, water, an ambiguous surface and a masked pixel.
    samples = np.array([
        [.2866, .249, .2039, .311, .42],
        [.30, .22, .17, .31, .42],
        [.10, .17, .09, .61, .25],
        [.06, .08, .065, .02, .01],
        [.21, .23, .17, .26, .27],
        [np.nan] * 5,
    ])
    return ga.Image(samples.T[:, None, :], 4326, from_origin(70, 31, .01, .01),
                    ("B04", "B03", "B02", "B08", "B11"), units="reflectance")


def test_indices_and_missing_bands():
    im = sample_image()
    location = 30.995, 70.005
    report = im.inspect(*location)
    sw = 2 * .42 / (.42 + .311)
    other = .311 / (.311 + .2866) + .249 / (.249 + .42)
    assert report["indices"] == pytest.approx(dict(NDVI=(.311-.2866)/(.311+.2866),
                                                 BSI=(.42+.2866-.311-.2039)/(.42+.2866+.311+.2039),
                                                 MNDWI=(.249-.42)/(.249+.42),
                                                 IBI=(sw-other)/(sw+other),
                                                 NDWI=(.249-.311)/(.249+.311),
                                                 NDBI=(.42-.311)/(.42+.311)))
    assert list(report["spectrum"]) == ["blue", "green", "red", "nir", "swir"]
    assert report["land_cover"] == "Built-up" and report["validation"] is None
    text = im._readout(*location)
    assert "bare soil" in text and "<svg" in text and "Confidence unavailable" in text
    assert im.inspect(30.995, 70.045)["land_cover"] == "Uncertain"
    assert im._readout(30.995, 70.055) == im._readout(0, 0) == "No valid pixel here."
    four = im.with_data(im.to_numpy()[:4], im.names[:4], units="reflectance")
    assert four.inspect(*location)["indices"]["NDBI"] is None
    assert four.inspect(*location)["land_cover"] == "Uncertain"
    assert "NDBI needs SWIR" in four._readout(*location)
    rgb = im.with_data(im.to_numpy()[:3]*255, ("red", "green", "blue"), units="RGB level")
    assert not rgb.inspect(*location)["spectrum"] and "<svg" not in rgb._readout(*location)
    assert inspector._indices(dict(red=0, nir=0, green=-1)) == dict.fromkeys(("NDVI", "NDWI", "NDBI", "BSI", "MNDWI", "IBI"))


def test_validate_on_independent_points():
    im = sample_image()
    points = gpd.GeoDataFrame({"class": ["Built-up", "Other", "Vegetation", "Water", "Other"]},
                              geometry=[Point(70.005 + i*.01, 30.995) for i in range(5)], crs=4326)
    table = im.validate_land_cover(points.to_crs(32642))
    assert table.loc["Built-up", "precision"] == .5
    assert table.loc["Uncertain", "Other"] == 1
    assert table.loc["Water", "precision"] == table.loc["Vegetation", "precision"] == 1
    assert "50% (1/2" in im._readout(30.995, 70.005)
    with pytest.raises(ValueError, match="one independent"):
        im.validate_land_cover(points.iloc[[1, 1]])
    with pytest.raises(ValueError, match="reference labels"):
        im.validate_land_cover(points.assign(truth="unknown"), "truth")
    with pytest.raises(ValueError, match="outside"):
        im.validate_land_cover(points.set_geometry(points.translate(xoff=1)))


def test_swir_nearest_calibration_and_nodata(tmp_path):
    xml = b'<r><BOA_QUANTIFICATION_VALUE>10000</BOA_QUANTIFICATION_VALUE>' \
          b'<BOA_ADD_OFFSET band_id="11">-1011</BOA_ADD_OFFSET></r>'
    q, (offset,) = calibration(xml, "05.11", (11,))
    assert offset == -1011
    data = np.array([[[2011, 0], [3011, 4011]]], dtype="uint16")
    path = raster(tmp_path / "B11.tif", data, T * Affine.scale(2))
    source = OpenData()
    source.items["x"] = {"assets": {"B11": {"href": str(path)}}}
    source.metadata["x"] = {"B11 offset": offset, "Quantification": q}
    band = source.fetch_swir("x", CRS, T * Affine.translation(1, 1), (3, 3))
    np.testing.assert_allclose(band, [[.1, np.nan, np.nan], [.2, .3, .3], [.2, .3, .3]])


def test_compare_grids_and_sample_actual_output(tmp_path):
    source = WithSwir()
    m = make_map(tmp_path, source)
    location = 36.4, 74.55
    original = m.inspect(*location)
    assert original["auxiliary"] and original["spectrum"]["swir"] == pytest.approx(.42)
    assert m.image("swir").tags["NATIVE_SPACING_M"] == 20
    assert m.image("swir").sample(*location)["swir"] == pytest.approx(.42)
    m.run()
    after = m.inspect(*location)
    assert after["label"] == "2.5 m estimate" and after["original"]
    assert original["indices"] == after["indices"] and original["values"] != after["values"]
    assert m.view.options == ("Slider", "10 m", "2.5 m", "Hide")
    assert not hasattr(m, "grid_button") and not hasattr(ga, "export_1m")
    assert "2.5 m estimate" in m.swipe.right and "10 m" in m.swipe.left
    m.map.set_trait("bounds", ((36.3997, 74.5495), (36.4003, 74.5505)))
    m.inspect_button.value = True
    m._inspect(type="click", coordinates=location)
    assert "NDBI" in m.readout.value and "B11 (20 m)" in m.readout.value
    assert all(k in m.readout.value for k in ("BSI", "IBI", "MNDWI"))
    m._inspect(type="click", coordinates=(36.4, 74.5499))
    assert "10 m original" in m.readout.value
    with pytest.raises(ValueError):
        m.compare("1 m")
    m._on_pick(interactive=False)
    assert source.calls == 1 and m.view.options == ("10 m", "Hide")
    m.clear()
    assert not m._layers and not m._swir_cache


def test_missing_swir_does_not_block_scene(tmp_path):
    class Missing(WithSwir):
        def fetch_swir(self, *args):
            raise ValueError("Unavailable")

    m = make_map(tmp_path, Missing())
    report = m.inspect(36.4, 74.55)
    assert "B11 unavailable" in report["swir_status"] and report["indices"]["NDBI"] is None
    assert report["indices"]["NDVI"] is not None
    m.run()
    assert m.audit["checks"]["passed"]


def test_late_swir_result_and_validation_do_not_follow_scene(tmp_path):
    started, release = Event(), Event()

    class Delayed(WithSwir):
        def fetch_swir(self, image_id, crs, t, shape):
            if image_id == "A":
                started.set()
                release.wait(3)
            return np.full(shape, .48 if image_id == "A" else .22)

    async def exercise():
        m = make_map(tmp_path, Delayed())
        assert await asyncio.to_thread(started.wait, 3)
        m.inspect_button.value = True
        m._inspect(type="click", coordinates=(36.4, 74.55))
        assert "Loading SWIR" in m.readout.value
        points = gpd.GeoDataFrame({"class": ["Other"]}, geometry=[Point(74.55, 36.4)], crs=4326)
        with pytest.raises(ValueError, match="Wait"):
            m.validate_land_cover(points)
        m.pick.value = "B"
        release.set()
        await m.wait()
        assert m.inspect(36.4, 74.55)["spectrum"]["swir"] == pytest.approx(.22)
        assert not m._statuses and not m.readout.value.startswith("Loading")
        m.validate_land_cover(points)
        assert "validation" in m._now
        m.pick.value = "A"
        await m.wait()
        assert "validation" not in m._now
        assert m.inspect(36.4, 74.55)["spectrum"]["swir"] == pytest.approx(.48)

    asyncio.run(exercise())


def test_earth_engine_b11_uses_same_scene_and_rejects_different_grid(tmp_path):
    from geoastra.sources import COLLECTION, EarthEngine

    class FakeEE:
        def Image(self, name):
            assert name == f"{COLLECTION}/scene"
            return self

        def select(self, band):
            assert band == "B11"
            return self

        def unmask(self, value):
            assert value == 0
            return self

        def toUint16(self):
            return self

        @property
        def data(self):
            return self

        def computePixels(self, options):
            assert options["grid"]["dimensions"] == {"width": 3, "height": 1}
            assert options["grid"]["crsCode"] == CRS
            data = np.array([[[1300, 0, 2300]]], dtype="uint16")
            return raster(tmp_path / "ee.tif", data).read_bytes()

    src = EarthEngine(FakeEE())
    np.testing.assert_allclose(src.fetch_swir("scene", CRS, T, (1, 3)), [[.13, np.nan, .23]])
    with pytest.raises(ValueError, match="different grid"):
        src.fetch_swir("scene", CRS, T * Affine.translation(1, 0), (1, 3))


def test_retry_failed_https_open_with_python_reader(monkeypatch):
    import fsspec
    import rasterio

    src = OpenData()
    monkeypatch.setattr(src, "_signed", lambda href: href)
    calls = []
    fs = object()
    monkeypatch.setattr(fsspec, "filesystem", lambda *a, **k: fs)

    def op(path, opener=None):
        calls.append(opener)
        if opener is None:
            raise rasterio.errors.RasterioIOError("not recognized as a supported dataset name")
        return "opened"

    monkeypatch.setattr(rasterio, "open", op)
    assert src._open("https://example.org/B02.tif") == "opened"
    assert src._open("https://example.org/B11.tif") == "opened"
    assert calls == [None, fs, fs]
    with pytest.raises(rasterio.errors.RasterioIOError):
        src._open("local.tif")


def training_example(tmp_path):
    class Land(WithSwir):
        def fetch(self, *args):
            data, crs, t = super().fetch(*args)
            data[:, :, :22] = np.array([.15, .14, .12, .18])[:, None, None]
            data[:, :, 22:] = np.array([.1, .2, .1, .58])[:, None, None]
            data[:, 0, 0] = 0
            return data, crs, t

    m = make_map(tmp_path, Land())
    im = m.image("original")

    def points(row):
        return gpd.GeoDataFrame({"class": ["Built-up"] * 4 + ["Vegetation"] * 4}, crs=im.crs,
                                geometry=[Point(im.transform * (x+.5, row+.5))
                                          for x in [4, 7, 10, 14, 28, 31, 34, 38]])
    return m, points(5), points(15)


def test_train_validate_and_predict(tmp_path):
    m, train, test = training_example(tmp_path)
    with pytest.raises(ValueError, match="Train"):
        m.classify_land_cover()
    with pytest.raises(ValueError, match="two classes"):
        m.train_land_cover(train.iloc[:4])
    train.to_file(tmp_path / "train.gpkg")
    summary = m.train_land_cover(tmp_path / "train.gpkg")
    assert summary["samples"] == 8 and len(summary["features"]) == 11
    p = test.to_crs(4326).geometry.iloc[0]
    sample = m.inspect(p.y, p.x)
    assert sample["classifier"] == "Random Forest" and sample["land_cover"] == "Built-up"
    assert sample["validation"] is None
    with pytest.raises(ValueError, match="overlaps"):
        m.validate_land_cover(train)
    with pytest.raises(ValueError, match="overlaps"):
        m.validate_land_cover(train.set_geometry(train.translate(yoff=1)))
    test.loc[1, "class"] = "Bare soil"
    table = m.validate_land_cover(test.to_crs(4326))
    assert table.attrs["accuracy"] == 7/8 and table.loc["Built-up", "Bare soil"] == 1
    assert m.inspect(p.y, p.x)["validation"]["precision"] == .75
    assert "Confusion matrix" in m.cover_result.value
    m.run()
    assert m.inspect(p.y, p.x)["classifier"] == "Random Forest"
    out = m.classify_land_cover()
    arr = out.to_numpy(1)
    assert arr[15,4] == 3 and arr[15,32] == 2 and np.isnan(arr[0,0])
    assert "Built-up" in out._readout(p.y, p.x)
    assert out.show().layers[-1].url.startswith("data:image/png")
    path = out.to_geotiff(tmp_path / "classes.tif")
    assert "3=Built-up" in ga.open_image(path).tags["CLASS_CODES"]
    m.reset_land_cover()
    assert m.inspect(p.y, p.x)["classifier"] == "Screening rules"
    assert m.cover_report is None
    m.train_land_cover(train)
    m.pick.value = "B"
    assert m.image()._classifier is None


def test_uploaded_points_cpu_training(tmp_path):
    m, train, test = training_example(tmp_path)
    m._now.pop("swir")
    train.to_parquet(tmp_path / "labels.parquet")
    payload = (tmp_path / "labels.parquet").read_bytes()
    import datetime
    m.training_file.value = (dict(name="labels.parquet",type="",size=len(payload),
                                content=memoryview(payload),last_modified=datetime.datetime.now()),)
    assert "Random Forest" in m.cover_result.value and not m.training_file.value
    assert len(m._now["classifier"]["features"]) == 6
    assert m.validate_land_cover(test).attrs["accuracy"] == 1
    assert m.classify_land_cover().to_numpy(1)[10,30] == 2


def test_mixed_built_up_signal_is_not_a_reference_label():
    s = {"blue": .12, "green": .15, "red": .15, "nir": .189, "swir": .204}
    indices = inspector._indices(s)
    assert indices["IBI"] > 0 and indices["NDBI"] < .1
    assert inspector._cover(indices) == "Uncertain"

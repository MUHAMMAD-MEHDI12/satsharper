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
    assert report["indices"] == pytest.approx(dict(NDVI=(.311-.2866)/(.311+.2866),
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
    assert inspector._indices(dict(red=0, nir=0, green=-1)) == dict.fromkeys(("NDVI", "NDWI", "NDBI"))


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
    m.export_1m()
    assert m.view.value == "Slider" and m.right_grid.value == "1 m"
    assert "1 m grid" in m.swipe.right and "10 m" in m.swipe.left
    assert m._layers["1 m"].visible and not m._layers["2.5 m"].visible
    assert m.image("1 m", point=location).shape == (4, 1, 1)
    assert m.image("right").shape[1] == m.image("left").shape[1] * 10
    assert m.inspect(*location)["values"] == original["values"]
    assert m.inspect(*location)["indices"] == original["indices"]
    m.map.set_trait("bounds", ((36.3997, 74.5495), (36.4003, 74.5505)))
    m.cells.value = True
    assert m.map.zoom >= 20
    coarse, fine = m._layers["10 m cells"], m._layers["1 m cells"]
    assert coarse.pane == "ss_low" and fine.pane == "ss_high"
    assert len(fine.locations)-2 == (len(coarse.locations)-2)*10
    m.inspect_button.value = True
    m._inspect(type="click", coordinates=location)
    assert "NDBI" in m.readout.value and "B11 (20 m)" in m.readout.value
    assert "repeated 10 m" in m.readout.value
    m._inspect(type="click", coordinates=(36.4, 74.5499))
    assert "10 m original" in m.readout.value
    m.compare("Slider", right="2.5 m")
    assert coarse not in m.map.layers and fine not in m.map.layers
    assert m._layers["2.5 m"].visible and not m._layers["1 m"].visible
    assert ga.show(m.grid_1m) is m
    assert m.right_grid.value == "1 m" and "1 m" in m.swipe.right
    m.compare("1 m")
    assert m.swipe.panes == () and not m._layers["10 m"].visible
    assert "1 m cells" in m._layers and "10 m cells" not in m._layers
    m.opacity.value = 0
    assert m._layers["1 m"].opacity == 0 and "1 m cells" not in m._layers
    m.compare("Hide")
    assert not m._layers["1 m"].visible
    m.compare("Slider", right="1 m")
    with pytest.raises(ValueError):
        m.compare("Slider", right="missing")
    m._on_pick(interactive=False)
    assert source.calls == 1 and m.grid_1m is None
    assert "1 m" not in m.view.options and "1 m" not in m._layers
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
    m.export_1m()
    assert m.grid_1m_checks["passed"]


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

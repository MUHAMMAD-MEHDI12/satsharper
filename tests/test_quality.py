"""Offline tests of scientific and user-facing contracts."""

import json
from pathlib import Path
import sys
import subprocess

import numpy as np
from PIL import Image
import pytest
import rasterio
from rasterio.transform import Affine
from rasterio.warp import transform
from shapely.geometry import Polygon, mapping
import geoastra as ss
from geoastra import core
from geoastra.sources import calibration, OpenData

CRS = "EPSG:32643"
T = Affine(10, 0, 431800, 0, -10, 3487130)


def raster(path, a, t=T, crs=CRS, names=None):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        count=len(a),
        height=a.shape[1],
        width=a.shape[2],
        dtype=a.dtype,
        crs=crs,
        transform=t,
    ) as ds:
        ds.write(a)
        if names:
            ds.descriptions = names
    return path


def test_cpu_standalone_and_no_torch(tmp_path):
    data = np.full((4, 71, 40), 1500, dtype="uint16")
    data[:, 4:6, :] = 0
    src = raster(tmp_path / "input.tif", data)
    code = "import sys, geoastra as ss; ss.sharpen(sys.argv[1]); assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code, str(src)], check=True)
    out = tmp_path / "input_2_5m.tif"
    checks = ss.check(src, out)
    assert checks["passed"] and checks["valid_pixels"] == 69 * 40
    with rasterio.open(out) as ds:
        assert ds.scales == (0.0001,) * 4 and ds.descriptions == tuple(core.NAMES)
        assert "Bicubic" in ds.tags()["Method"]
        assert ds.tags()["GeoAstra"] == ss.__version__
        assert (ds.read() == data.repeat(4, 1).repeat(4, 2)).all()
    with pytest.raises(ValueError, match="different path"):
        ss.sharpen(src, src)


def test_cpu_seams_and_mask():
    x = np.random.default_rng(33).uniform(0.04, 0.6, (4, 137, 61)).astype("float32")
    result = ss.super_resolve(x)
    full = np.stack([np.asarray(Image.fromarray(a).resize((244, 548), Image.Resampling.BICUBIC)) for a in x])
    np.testing.assert_allclose(result, core.keep_measured_values(full, x), atol=1e-6)
    x[:, 60:67, 19:22] = 0
    y = ss.super_resolve(x)
    np.testing.assert_allclose(core.block_mean(y), x, atol=2e-7)
    assert (y[:, 240:268, 76:88] == 0).all() and y.min() >= 0


@pytest.mark.parametrize(
    "t,crs",
    [
        (Affine(10, 0, 0, 0, -20, 200), CRS),
        (Affine(-10, 0, 400, 0, -10, 200), CRS),
        (T, "EPSG:4326"),
        (T, "EPSG:2263"),
        (T, None),
    ],
)
def test_reject_wrong_grids(tmp_path, t, crs):
    with pytest.raises(ValueError):
        core.read_low_res(raster(tmp_path / "bad.tif", np.ones((4, 12, 12), "uint16"), t, crs))


def test_local_input_contract(tmp_path):
    data = np.full((4, 20, 22), 0.2, "float32")
    data[0, 1, 2] = np.nan
    path = raster(tmp_path / "x.tif", data)
    a, _, _ = core.read_low_res(path)
    assert (a[:, 1, 2] == 0).all() and a[1, 1, 1] == np.float32(0.2)
    src = raster(tmp_path / "dn.tif", np.full((4, 20, 22), 3000, "uint16"))
    assert np.isclose(core.read_low_res(src, "offset")[0].mean(), 0.2)
    with pytest.raises(ValueError, match="band order"):
        core.read_low_res(raster(tmp_path / "order.tif", data, names=("B02", "B03", "B04", "B08")))
    with pytest.raises(ValueError, match="1000"):
        core.read_low_res(raster(tmp_path / "big.tif", np.ones((4, 1001, 3), "uint16")))
    with pytest.raises(ValueError, match="exactly"):
        core.read_low_res(raster(tmp_path / "extra.tif", np.ones((5, 10, 8), "uint16")))


def test_shift_or_missing_does_not_pass(tmp_path):
    a = np.full((4, 32, 28), 1250, dtype="uint16")
    a[:, 0, 0] = 0
    src = raster(tmp_path / "src.tif", a)
    out = ss.sharpen(src)
    with rasterio.open(out, "r+") as dst:
        dst.transform = Affine.translation(1, 0) * dst.transform
        dst.write(np.full((4, 4, 4), 1, "uint16"), window=rasterio.windows.Window(0, 0, 4, 4))
    check = ss.check(src, out)
    assert not check["passed"] and check["mask_mismatches"] == 16 and check["corner_shift_m"] == 1


def test_reference_errors(tmp_path):
    src = raster(tmp_path / "a.tif", np.full((4, 40, 30), 1250, "uint16"))
    high = ss.sharpen(src)
    ref = raster(tmp_path / "truth.tif", np.full((4, 160, 120), 0.25, "float32"), T * Affine.scale(0.25))
    metric = ss.validate_reference(high, ref, error_map=tmp_path / "error.tif")
    assert metric["pixels"] == 19200 and metric["rmse"] == pytest.approx(0.125)
    with rasterio.open(tmp_path / "error.tif") as err:
        assert err.read(1).mean() == pytest.approx(0.125)
    with pytest.raises(ValueError, match="matching"):
        ss.validate_reference(high, src)


def test_proxy():
    x = np.full((4, 22, 32), 0.25, "float32")
    x[:, 1, 1] = 0
    result = ss.reduced_resolution(x)
    assert result["pixels"] == 624 and result["estimate"]["mae"] == 0


def test_calibration():
    xml = b"<r><BOA_QUANTIFICATION_VALUE>10000</BOA_QUANTIFICATION_VALUE></r>"
    assert calibration(xml, "03.00") == (10000, [0.0] * 4)
    with pytest.raises(ValueError, match="calibration"):
        calibration(xml, "04.00")
    tags = "".join(f'<BOA_ADD_OFFSET band_id="{i}">-{1000 + i}</BOA_ADD_OFFSET>' for i in range(8))
    assert calibration(xml.replace(b"</r>", tags.encode() + b"</r>"), "05.11")[1] == [
        -1003,
        -1002,
        -1001,
        -1007,
    ]


def coords(x0, y0, x1, y1):
    xs, ys = zip(*[T * pt for pt in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]])
    x, y = transform(CRS, "EPSG:4326", xs, ys)
    return list(zip(x, y))


def test_aoi_holes_and_bounds():
    a = np.ones((4, 20, 20), "float32")
    geom = mapping(Polygon(coords(2, 2, 18, 18), [coords(5, 5, 10, 10)]))
    clip = core.clip_to_area(a, geom, CRS, T)
    assert (clip[0] > 0).sum() == 16 * 16 - 25


def test_quality_mask_and_calibration_together(tmp_path):
    src = OpenData()
    bands = {}
    for name in ("B04", "B03", "B02", "B08", "SCL"):
        a = np.full((1, 32, 32), 2200, "uint16")
        if name == "SCL":
            a = np.full((1, 16, 16), 4, "uint8")
            a[:, 5:7, 6:9] = 9
        bands[name] = {
            "href": str(raster(tmp_path / (name + ".tif"), a, T * Affine.scale(2) if name == "SCL" else T))
        }
    src.items["x"] = {"assets": bands}
    src._calibration = lambda f: (10000, [-1000.0] * 4)
    g = mapping(Polygon(coords(4, 4, 24, 24)))
    a, crs, t = src.fetch("x", g)
    assert (a[0] == 0).sum() == 24 and np.isclose(a.max(), 0.12)
    assert 0 < src._clear(src.items["x"], g)[0] < 1


def test_map_offline(tmp_path):
    path = raster(tmp_path / "input.tif", np.full((4, 20, 20), 2050, "uint16"))
    m = ss.Map(folder=tmp_path)
    m.use_image(path)
    m.inspect_button.value = True
    lon, lat = transform(CRS, "EPSG:4326", [431875], [3487055])
    m._inspect(type="click", coordinates=(lat[0], lon[0]))
    assert "0.2050" in m.readout.value
    m.opacity.value = 0.7
    files = m.run()
    assert m._layers["2.5 m"].opacity == 0.7
    assert [x.name for x in m.map.layers].count("2.5 m") == 1  # drawn once, so its opacity is not doubled
    m.compare("10 m")
    assert m._layers["10 m"] in m.map.layers
    audit = json.loads(Path(files["manifest"]).read_text())
    assert audit["checks"]["passed"] and audit["reduced_resolution"]["status"] == "ok"
    assert audit["source_and_method"]["Device"] == "CPU"
    m.clear()
    assert not m.files and not m._layers and Path(files["zip"]).exists()


def test_search_excludes_cloud_and_stale_results(tmp_path):
    class Images:
        def find(self, geom, start, end, cloud):
            assert cloud == 5
            return [{"id": "a", "clear": 0.8, "date": "2025-12-01"}]

        def fetch(self, *args):
            raise AssertionError("Cloudy scene should not be fetched")

    m = ss.Map(source=Images(), folder=tmp_path)
    m.set_box(31.50, 74.29)
    with pytest.raises(ValueError, match="quality"):
        m.find_images("2025-12-01", "2025-12-01", 5)
    assert not m.files and m._now is None


def test_model_overlap_and_rng():
    torch = pytest.importorskip("torch")

    def model(t):
        return torch.nn.functional.interpolate(t, scale_factor=4, mode="nearest")

    x = np.random.default_rng(3).uniform(0.02, 0.4, (4, 243, 195)).astype("float32")
    before = torch.random.get_rng_state()
    y = ss.super_resolve(x, model)
    assert torch.equal(before, torch.random.get_rng_state())
    np.testing.assert_allclose(y, x.repeat(4, 1).repeat(4, 2), atol=1e-6)
    with pytest.raises(ValueError, match="tensor"):
        ss.super_resolve(x, lambda a: a)
    with pytest.raises(ValueError, match="non-finite"):
        ss.super_resolve(x, lambda a: model(a) * float("nan"))


def _upload(widget, path):
    """Exercise the actual ipywidgets upload observer with a browser-style payload."""
    import datetime

    file = path.read_bytes()
    widget.value = (
        {
            "name": path.name,
            "content": memoryview(file),
            "size": len(file),
            "type": "application/octet-stream",
            "last_modified": datetime.datetime.now(datetime.timezone.utc),
        },
    )


@pytest.mark.parametrize("suffix", ["gpkg", "geojson", "parquet", "geoparquet", "pq"])
def test_vector_uploads(tmp_path, suffix):
    import geopandas as gpd

    m = ss.Map(folder=tmp_path)
    assert m._body.layout.display == "none" and m.map.zoom == 2
    m.fold.click()
    assert m._body.layout.display == ""
    m.auto.value = False
    poly = Polygon(coords(1, 1, 30, 30), [coords(9, 10, 12, 16)])
    data = gpd.GeoDataFrame({"id": [1]}, geometry=[poly], crs=4326)
    path = tmp_path / f"study.{suffix}"
    assert "." + suffix in m.up_area.accept.split(",")
    if suffix == "geojson":
        data.to_file(path, driver="GeoJSON")
    elif suffix == "gpkg":
        data.to_crs(CRS).to_file(path, driver="GPKG")
    else:
        data.to_crs(CRS).to_parquet(path)
    _upload(m.up_area, path)
    assert m.area and m.area["type"] == "Polygon", m.msg.value
    assert len(m.area["coordinates"]) == 2
    np.testing.assert_allclose(core.bounds_of(m.area), poly.bounds, atol=1e-6)
    m.layer_button.click()
    assert m.layer_box.layout.display == ""
    m.boundary_toggle.value = False
    assert m._layers["area"] not in m.map.layers
    m.boundary_toggle.value = True
    assert m._layers["area"] in m.map.layers
    m.clear()
    assert not m.files and m.area is None
    _upload(m.up_area, path)
    assert m.area and not m.up_area.value


def test_review_and_reference_upload(tmp_path):
    import zipfile

    src = raster(tmp_path / "source.tif", np.full((4, 12, 16), 1250, "uint16"))
    ref = raster(tmp_path / "independent.tif", np.full((4, 48, 64), 0.25, "float32"), T * Affine.scale(0.25))
    m = ss.Map(folder=tmp_path)
    m.use_image(src)
    m.run()
    assert "Before" in m.view_msg.value and "After" in m.view_msg.value
    m.verify_button.click()
    assert "Consistency checks passed" in m.quality.value
    assert m.review_box.layout.display == "" and m.review_tab.value == "Checks"
    m.review_tab.value = "Reference"
    _upload(m.reference_upload, Path(m.files["sharp"]))
    assert "independent reference" in m.reference_result.value and "reference" not in m.audit
    _upload(m.reference_upload, ref)
    assert "Reference comparison" in m.reference_result.value
    assert m.audit["reference"]["rmse"] == pytest.approx(0.125)
    with zipfile.ZipFile(m.files["zip"]) as z:
        assert "reference_error.tif" in z.namelist() and ref.name not in z.namelist()
        assert json.loads(z.read("run.json"))["reference"]["pixels"] == 48 * 64
    with rasterio.open(m.files["error_map"]) as err:
        assert err.read(1).mean() == pytest.approx(0.125) and err.crs.to_string() == CRS
    m.close_review.click()
    assert m.review_box.layout.display == "none"
    m.use_image(src)
    assert not m.audit and not m.reference_result.value and m.verify_button.layout.display == "none"


def test_review_detects_edit_with_same_means(tmp_path):
    src = raster(tmp_path / "source.tif", np.full((4, 16, 18), 1250, "uint16"))
    m = ss.Map(folder=tmp_path)
    m.use_image(src)
    m.run(validate=False)
    with rasterio.open(m.files["sharp"], "r+") as ds:
        a = ds.read()
        a[0, 0, 0] += 5
        a[0, 0, 1] -= 5
        ds.write(a)
    assert ss.check(src, m.files["sharp"])["passed"]
    assert not m.verify()["checks"]["passed"]
    assert m.save.disabled and "Changed" in m.quality.value
    m.clear()
    assert not m.save.disabled


def test_map_controls(tmp_path):
    m = ss.Map(folder=tmp_path)
    m.search_button.click()
    assert m.search_form.layout.display == ""
    m.layer_button.click()
    assert m.layer_box.layout.display == "" and m.search_form.layout.display == "none"
    m.basemap.value = "Streets"
    m._on_draw(action="created", geo_json={"geometry": {"type": "Point", "coordinates": [74.295, 31.505]}})
    assert (m.lat.value, m.lon.value) == (31.505, 74.295)
    assert m._body.layout.display == ""
    m.clear()
    assert m._layers == {}


def test_geoastra_names_and_previous_notebooks():
    import GeoAstra as ga
    import satsharper as previous

    for name in ss.__all__:
        assert getattr(ga, name) is getattr(previous, name) is getattr(ss, name)
    m = ga.Map()
    assert type(m).__name__ == "GeoAstra"
    assert "GeoAstra" in m.fold.tooltip
    assert Path(m.folder).name == "geoastra_output"
    assert not hasattr(m, "events") and not hasattr(ga, "find_events")
    assert m.fold.description == "Enhance"
    assert set(m._sections) == {"area", "image", "upload", "more"}
    assert set(m.map.panes) == {"ss_low", "ss_high"}
    assert not (Path(ss.__file__).parent / "data" / "archive.json.gz").exists()


@pytest.mark.parametrize("name", ["SatSharper", "GeoAstra"])
def test_reject_reference_from_either_name(tmp_path, name):
    values = np.full((4, 16, 16), 0.25, "float32")
    est = raster(tmp_path / "estimate.tif", values, T * Affine.scale(0.25))
    ref = raster(tmp_path / "ref.tif", values, T * Affine.scale(0.25))
    with rasterio.open(ref, "r+") as dst:
        dst.update_tags(**{name: "0.6.0"})
    with pytest.raises(ValueError, match="independent reference"):
        ss.validate_reference(est, ref)

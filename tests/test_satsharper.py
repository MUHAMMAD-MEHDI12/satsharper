"""Run before every new version:  pip install pytest  then  pytest
No internet and no AI model is needed. A simple stand-in is used for both."""
import json, os, zipfile

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine
from rasterio.warp import transform_bounds
from shapely.geometry import LineString, Point, Polygon

import satsharper
from satsharper import core, vector

AREA = Polygon([(74.53, 36.39), (74.57, 36.39), (74.56, 36.41), (74.53, 36.41)])
def MODEL(x):
    """Deliberately perturb brightness to test correction."""
    import torch
    return torch.nn.functional.interpolate(x, scale_factor=4, mode="bicubic") * 1.05


class Source:
    label = "test"

    def find(self, geom, start, end, cloud):
        return [{"id": "A", "clear": 1.0, "date": "2026-09-05 05:46"}, {"id": "B", "clear": 0.95, "date": "2026-09-10 05:46"}]

    def fetch(self, i, geom):
        w, h, t = core.make_grid(geom, "EPSG:32643", [10, 0, 399960, 0, -10, 4100040])
        y, x = np.mgrid[:h, :w]
        b = 0.2 + 0.1 * np.sin(x / 7) * np.cos(y / 9)
        a = np.stack([b, b * 1.1, b * 0.9, b * 1.5]).astype("float32")
        a[:, :4, :4] = 0
        return a, rasterio.crs.CRS.from_epsg(32643), t


def tool(folder,model=None):
    return satsharper.super_resolution(source=Source(), model=model, folder=str(folder))


@pytest.fixture
def shapes():
    return gpd.GeoDataFrame({"name": ["a"]}, geometry=[AREA], crs=4326).to_crs(32643)


@pytest.mark.parametrize("name,driver", [("a.shp", None), ("a.geojson", "GeoJSON"), ("a.gpkg", "GPKG"), ("a.kml", "KML"), ("a.gml", "GML"),
                                         ("a.fgb", "FlatGeobuf"), ("a.tab", "MapInfo File"), ("a.mif", "MapInfo File")])
def test_formats(tmp_path, shapes, name, driver):
    g = shapes.to_crs(4326) if name.endswith(("geojson", "kml")) else shapes
    g.to_file(tmp_path / name, driver=driver)
    up = {n: (tmp_path / n).read_bytes() for n in os.listdir(tmp_path)}
    z = tmp_path / "all.zip"
    with zipfile.ZipFile(z, "w") as f:
        for n, d in up.items():
            f.writestr("folder/" + n, d)
    for files in (str(tmp_path / name), up, {"all.zip": z.read_bytes()}):
        geom, kind = vector.area_of(satsharper.read_vector(files))
        assert kind == "polygon"
        assert np.allclose(core.bounds_of(geom), AREA.bounds, atol=1e-5)


def test_lines_points_and_mistakes(tmp_path, shapes):
    line = gpd.GeoDataFrame(geometry=[LineString([(74.5, 36.3), (74.52, 36.33)])], crs=4326)
    assert vector.area_of(line)[1] == "box"
    assert vector.area_of(gpd.GeoDataFrame(geometry=[Point(74.5, 36.3)], crs=4326))[1] == "point"
    shapes.to_file(tmp_path / "a.shp")
    up = {n: (tmp_path / n).read_bytes() for n in os.listdir(tmp_path)}
    for files, word in (({k: v for k, v in up.items() if not k.endswith("prj")}, ".prj"), ({k: v for k, v in up.items() if not k.endswith("shp")}, ".shp file is missing"),
                        ({"a.docx": b"x"}, "cannot read"), ({"a.geojson": b"x"}, "could not open")):
        with pytest.raises(ValueError, match=word):
            satsharper.read_vector(files)
    alone = {k: v for k, v in up.items() if k.endswith(("shp", "prj"))}          # .shx is missing: still works
    assert vector.area_of(satsharper.read_vector(alone))[1] == "polygon"
    (tmp_path / "t.csv").write_text("name,Latitude,Longitude\na,36.30,74.50\nb,36.33,74.52\n")
    assert vector.area_of(satsharper.read_vector(tmp_path / "t.csv"))[1] == "box"


def test_place_and_values_are_kept(tmp_path):
    pytest.importorskip("torch")
    m = tool(tmp_path,MODEL)
    m.set_box(36.40, 74.55, 2)
    m.find_images("2026-08-01", "2026-09-30")
    m.run(uncertainty=True)
    c = satsharper.check(m.files["original"], m.files["sharp"])
    assert c["same_crs"] and c["corner_shift_m"] == 0 and c["pixel_high_m"] == 2.5 and c["max_error"] < 1e-3
    assert set(zipfile.ZipFile(m.files["zip"]).namelist()) == {"original_10m.tif", "sharp_2_5m.tif", "check_report.txt", "before_after.png", "area.geojson", "run.json", "ai_uncertainty_2_5m.tif"}
    seen = lambda: [n for n in ("10 m", "2.5 m") if n in m._layers and m._layers[n].visible]
    assert m.view.value == "Slider" and seen() == ["10 m", "2.5 m"] and m.swipe.panes == ("ss_low", "ss_high")
    for what in ("10 m", "2.5 m"):
        m.compare(what)
        assert seen() == [what] and m.swipe.panes == ()
    m.compare("Hide")
    assert seen() == []
    out = satsharper.sharpen(m.files["original"], str(tmp_path / "s.tif"), model=MODEL)
    assert satsharper.check(m.files["original"], out)["corner_shift_m"] == 0


def test_picture_on_the_map_is_at_the_right_place():
    import base64, io
    from PIL import Image
    a = np.full((4, 200, 200), 0.1, "float32"); a[:, 60:70, 120:130] = 0.5       # one bright square
    t = Affine(10, 0, 460000, 0, -10, 4030000)
    for img, tr, sharp in ((a, t, False), (a.repeat(4, 1).repeat(4, 2), t * Affine.scale(0.25), True)):
        url, ((s, w), (n, e)) = core.map_overlay(img, "EPSG:32643", tr, (0.1, 0.5), sharp)
        p = np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).convert("RGBA")).astype(float)
        r, c = np.nonzero((p[..., 0] > 128) & (p[..., 3] > 0))
        X0, Y0, X1, Y1 = transform_bounds("EPSG:4326", "EPSG:3857", w, s, e, n)
        x = X0 + (c.mean() + 0.5) / p.shape[1] * (X1 - X0); y = Y1 - (r.mean() + 0.5) / p.shape[0] * (Y1 - Y0)
        from rasterio.warp import transform
        X, Y = transform("EPSG:3857", "EPSG:32643", [x], [y])
        assert abs(X[0] - 461250) < 3 and abs(Y[0] - 4029350) < 3


def test_large_area_is_shown_but_not_used(tmp_path):
    m = tool(tmp_path)
    big = json.dumps(gpd.GeoSeries([Point(74.5, 36.3).buffer(0.5)], crs=4326).__geo_interface__).encode()
    with pytest.raises(ValueError, match="too large"):
        m.add_vector({"big.geojson": big})
    assert m.area is None and "My area" in [l.name for l in m.map.layers]
    m.go.click()
    assert "First draw a box" in m.msg.value


def test_drawing_shows_the_real_image_and_the_panel_folds(tmp_path):
    m = tool(tmp_path)
    draw = lambda g: m._on_draw(None, action="created", geo_json={"type": "Feature", "geometry": g.__geo_interface__})
    draw(AREA)
    assert "2026-09-05" in m.msg.value and m._layers["10 m"].visible and m.view.options == ("10 m", "Hide")
    south_west, north_east = m._layers["10 m"].bounds
    assert south_west[0] <= 36.39 and south_west[1] <= 74.53 and north_east[0] >= 36.41 and north_east[1] >= 74.57
    m.go.click()
    assert "Check passed" in m.msg.value and m._body.layout.display == "none" and not m.log_box.outputs
    m.fold.click()
    assert m._body.layout.display == ""
    draw(AREA)                                                       # a new drawing removes the old result
    assert "2.5 m" not in m._layers and m.swipe.panes == () and [l.name for l in m.map.layers].count("My area") == 1

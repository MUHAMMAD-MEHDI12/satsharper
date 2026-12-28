"""Disaster images: search, place selection, reading and the map panel. No internet is needed."""

import json

import numpy as np
import pytest
import rasterio
import requests
from rasterio.transform import from_origin
from rasterio.warp import transform, transform_geom
from shapely.geometry import box, mapping

import satsharper as ss
from satsharper import events as E

LON, LAT = 22.639, 32.766  # Derna
CRS = "EPSG:32634"


def cog(path, x, y, n, px, value, hole=False):
    """A small stand-in for one Maxar file: every pixel holds its scene value, with one bright square at (x, y)."""
    a = np.full((3, n, n), value, "uint8")
    c = n // 2
    a[:, c - 10 : c + 10, c - 10 : c + 10] = 250
    if hole:
        a[:, :, : n // 4] = 0
    with rasterio.open(
        path, "w", driver="GTiff", width=n, height=n, count=3, dtype="uint8", crs=CRS,
        transform=from_origin(x - c * px, y + c * px, px, px), tiled=True, blockxsize=256, blockysize=256,
    ) as f:  # fmt: skip
        f.write(a)
        f.build_overviews([2, 4], rasterio.enums.Resampling.average)
    half = c * px
    return mapping(box(*box(x - half, y - half, x + half, y + half).bounds))


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A Maxar list and a Vantor catalog on disk."""
    (x,), (y,) = transform("EPSG:4326", CRS, [LON], [LAT])
    old, new, calls = [], {}, []
    for cid, day, v, cloud in (("A1", "2023-07-01", 60, 0), ("A0", "2023-06-01", 90, 60), ("B1", "2023-09-13", 160, 2), ("B2", "2023-09-20", 200, 0)):
        path = tmp_path / f"{cid}.tif"
        g = cog(path, x, y, 1400, 1.0, v, hole=cid == "B2")
        old.append(
            {
                "type": "Feature",
                "geometry": transform_geom(CRS, "EPSG:4326", g),
                "properties": {"datetime": day + "T09:00:00Z", "catalog_id": cid, "gsd": 0.5, "utm_zone": 34, "quadkey": "1", "tile:clouds_percent": cloud,
                               "tile:data_area": 20.0, "visual": str(path)},
            }
        )  # fmt: skip
    base = "https://vantor-opendata.s3.amazonaws.com/events/"
    new[E.VANTOR] = {"links": [{"rel": "root", "href": E.VANTOR}, {"rel": "child", "href": base + "Libya-Flooding-Aug-2026/collection.json"}]}
    b = [LON - 0.05, LAT - 0.05, LON + 0.05, LAT + 0.05]
    new[base + "Libya-Flooding-Aug-2026/collection.json"] = {
        "id": "Libya-Flooding-Aug-2026", "description": "Heavy <b>rain</b>.", "odp:event_date": "2026-08-09T00:00:00Z",
        "extent": {"spatial": {"bbox": [b, b, b]}, "temporal": {"interval": [["2026-01-01T00:00:00Z", "2026-08-12T00:00:00Z"]]}},
        "links": [{"rel": "item", "href": base + "Libya-Flooding-Aug-2026/p.json"}, {"rel": "item", "href": "q.json"}],
    }  # fmt: skip
    for k, day, phase, src in (("p", "2026-01-01", "pre-event", 0), ("q", "2026-08-12", "post-event", 2)):
        new[base + f"Libya-Flooding-Aug-2026/{k}.json"] = {
            "id": k, "geometry": old[src]["geometry"], "properties": {"datetime": day + "T00:00:00Z", "phase": phase, "pan_gsd": 0.4, "eo:cloud_cover": 1},
            "assets": {"visual": {"href": old[src]["properties"]["visual"]}},
        }  # fmt: skip

    def get(url, timeout=0):
        calls.append(url)
        if "Libya-Floods-Sept-2023" in url:
            return {"features": old}
        if url in new:
            return new[url]
        raise requests.ConnectionError(url)

    def no_place(*_):
        raise ValueError("no internet in tests")

    monkeypatch.setattr(E, "_get", get)
    monkeypatch.setattr(E, "_catalog", None)
    monkeypatch.setattr("satsharper.event_ui.search_place", no_place)
    return calls


def test_search_words_countries_and_spelling():
    c = E.Catalog()
    ids = lambda q, h=None: [e.id for e in c.search(q, h)]
    assert ids("nepal") == ["Nepal-Floods-Sept-2024", "Nepal-Earthquake-Nov-2023", "Nepal-Earthquake-Apr-2015"]
    assert ids("Hazards in Nepal") == ids("nepal") and ids("nepal flood") == ["Nepal-Floods-Sept-2024"]
    assert ids("libia") == ids("derna") == ["Libya-Floods-Sept-2023"]
    assert ids("glacial lake") == ["India-Floods-Oct-2023"]
    assert ids("pakistan") == ["pakistan-flooding22", "afghanistan-earthquake22"]  # the main country first
    assert set(ids("usa", "Fire")) >= {"Maui-Hawaii-fires-Aug-23", "WildFires-LosAngeles-Jan-2025"}
    assert ids("atlantis") == [] and len(ids("")) == 55
    dates = [e.start for e in c.search("")]
    assert dates == sorted(dates, reverse=True)
    assert [e.id for e in c.near(36.2, 36.16)] == ["Kahramanmaras-turkey-earthquake-23"]


def test_new_events_come_from_the_live_list(world):
    table = ss.find_events("libya")
    assert list(table.id) == ["Libya-Flooding-Aug-2026", "Libya-Floods-Sept-2023"]
    assert table.iloc[0].countries == "Libya" and table.iloc[0].hazard == "Flood" and table.iloc[0].date == "2026-08-09"
    n = len(world)
    ss.find_events("nepal")
    assert len(world) == n  # the list is asked only once


def test_older_events_work_when_the_live_list_is_down(monkeypatch):
    def down(*_):
        raise requests.ConnectionError()

    monkeypatch.setattr(E, "_get", down)
    c = E.Catalog()
    c.refresh()
    assert len(c.search("nepal")) == 3 and "older events" in c.note
    with pytest.raises(ValueError, match="did not open"):
        c.items(c.search("nepal")[0])


def test_before_after_choice_place_and_pixels(world, tmp_path):
    c = E.catalog()
    e = c.search("derna")[0]
    lon, lat = c.spot(e)
    assert abs(lon - LON) < 1e-6 and abs(lat - LAT) < 1e-6
    b = (LAT - 0.002, LON - 0.002, LAT + 0.002, LON + 0.002)
    left, right = E.choose(c.scenes(e, b))
    assert (left["date"], right["date"]) == ("2023-07-01", "2023-09-13")
    t, w, h, _ = E.view_grid(b, 400, 480)
    for s, v in ((left, 60), (right, 160)):
        a = E.read(s["items"], "EPSG:3857", t, w, h)
        assert (a[3] == 255).all() and abs(int(np.median(a[0])) - v) <= 1
        r, q = np.nonzero(a[0] > 230)  # the bright square is at the true place
        X, Y = t * (q.mean() + 0.5, r.mean() + 0.5)
        (x,), (y,) = transform("EPSG:3857", CRS, [X], [Y])
        (x0,), (y0,) = transform("EPSG:4326", CRS, [LON], [LAT])
        assert abs(x - x0) < 1.5 and abs(y - y0) < 1.5
    path = tmp_path / "out.tif"
    px = E.save_view(right, b, path)
    with rasterio.open(path) as f:
        assert f.crs == CRS and px == f.res[0] == 0.5 and f.count == 3
        assert "CC BY-NC" in f.tags()["LICENSE"] and f.tags()["DATE"] == "2023-09-13"
        assert abs(int(np.median(f.read(1))) - 160) <= 1


def test_empty_parts_are_transparent_and_bad_files_are_reported(world, tmp_path):
    c = E.catalog()
    items = [i for i in c.items(c.search("derna")[0]) if i["date"] == "2023-09-20"]
    s, w, n, e = LAT - 0.0055, LON - 0.0068, LAT + 0.0055, LON + 0.0068
    t, W, H, _ = E.view_grid((s, w, n, e), 300, 300)
    a = E.read(items, "EPSG:3857", t, W, H)
    assert (a[3, 100:200, :40] == 0).all() and (a[3, 100:200, 150:250] == 255).all()
    with pytest.raises(ValueError, match="did not open"):
        E.read([{"url": str(tmp_path / "no.tif")}], "EPSG:3857", t, W, H)
    with pytest.raises(ValueError, match="Zoom in"):
        E.read(items * 50, "EPSG:3857", t, W, H)


def test_panel_from_search_to_slider_and_back(world, tmp_path):
    m = ss.Map(folder=str(tmp_path / "out"))
    p = m.events
    on = lambda: m.swipe.panes == ("ev_low", "ev_high")
    seen = lambda: [k for k, x in p._images.items() if x.visible and x in m.map.layers]
    p.button.click()
    assert p.box.layout.display == "" and len(p.list.options) == 56
    p.text.value = "libya"
    assert [o[1] for o in p.list.options] == ["Libya-Flooding-Aug-2026", "Libya-Floods-Sept-2023"]
    assert p.event.id == "Libya-Flooding-Aug-2026" and on(), p.msg.value
    assert "&lt;b&gt;rain" in p.about.value and "2026-08-12" in p.title.value
    p.older.click()
    assert p.event.id == "Libya-Floods-Sept-2023" and m.swipe.left == "Before · 2023-07-01" and m.swipe.right == "After · 2023-09-13" and "CC BY-NC" in p.title.value
    assert abs(m.map.center[0] - LAT) < 1e-6 and m.map.zoom == 17 and on()
    first = p._images["After"].url
    p.right.value = next(v for t, v in p.right.options if "2023-09-20" in t)
    assert p._images["After"].url != first and on() and "2023-09-20" in p.title.value
    p.mode.value = "Before"
    assert not on() and seen() == ["Before"]
    p.mode.value = "Slider"
    assert on() and seen() == ["Before", "After"]
    m.map.set_trait("bounds", ((LAT - 0.0005, LON - 0.001), (LAT + 0.0005, LON + 0.001)))
    m.map.zoom = 19
    old = p._view
    p.follow()
    assert p._view != old and on()  # a closer zoom loads finer pixels, the slider stays
    import zipfile

    z = p.download()
    assert sorted(zipfile.ZipFile(z).namelist()) == ["after_2023-09-20_right.tif", "before_2023-07-01_left.tif", "source.txt"]
    p.older.click()
    assert "oldest" in p.msg.value and p.event.id == "Libya-Floods-Sept-2023"
    p.all.click()
    assert p.event is None and not on() and p._pins in m.map.layers
    p.quit.click()
    assert p._pins is None and not p._images and p.bar.layout.display == "none"
    p.text.value = "zzzzqq"
    assert "No free disaster images" in p.msg.value


def test_sentinel_work_and_disaster_images_do_not_mix(world, tmp_path):
    from test_satsharper import AREA, MODEL, Source

    m = ss.super_resolution(source=Source(), model=MODEL, folder=str(tmp_path))
    m.set_box(36.40, 74.55, 2)
    m.find_images("2026-08-01", "2026-09-30")
    m.run()
    assert m.swipe.panes == ("ss_low", "ss_high")
    m.events.open("Libya-Floods-Sept-2023")
    assert m.swipe.panes == ("ev_low", "ev_high") and m.compare_box.layout.display == "none"
    m.events.close()
    assert m.swipe.panes == ("ss_low", "ss_high") and m.compare_box.layout.display == ""
    m.events.open("Libya-Floods-Sept-2023")
    m._on_draw(None, action="created", geo_json={"type": "Feature", "geometry": AREA.__geo_interface__})
    assert m.events.event is None and m.swipe.panes == () and m._layers["10 m"].visible


def test_cloudy_strips_are_not_chosen(world, tmp_path):
    """The cloud number of a strip says little about one place, so the place itself is checked."""
    c = E.catalog()
    c.refresh()
    e = c.search("libya")[0]
    items = c.items(e)
    white = tmp_path / "white.tif"
    (x,), (y,) = transform("EPSG:4326", CRS, [LON], [LAT])
    cog(white, x, y, 1400, 1.0, 230)
    after = next(i for i in items if not i["before"])
    e._items = items + [{**after, "key": "w", "date": "2026-08-10", "url": str(white), "cloud": 0.0}]
    lon, lat = c.spot(e)
    left, right = E.choose(c.scenes(e, (lat - 0.002, lon - 0.002, lat + 0.002, lon + 0.002)))
    assert right["date"] == "2026-08-12" and left["before"]

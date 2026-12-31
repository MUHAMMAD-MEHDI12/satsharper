"""Disaster images: search, place selection, reading and the map panel. No internet is needed."""


import numpy as np
import pytest
import rasterio
import requests
from rasterio.transform import from_origin
from rasterio.warp import transform, transform_geom
from shapely.geometry import box, mapping

import geoastra as ss
from geoastra import events as E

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
    monkeypatch.setattr(E, "_catalog", E.Catalog(bundled=False))
    monkeypatch.setattr("geoastra.event_ui.search_place", no_place)
    return calls


def test_search_words_countries_and_spelling():
    c = E.Catalog(bundled=False)
    ids = lambda q, h=None: [e.id for e in c.search(q, h)]
    assert ids("nepal") == ["Nepal-Floods-Sept-2024", "Nepal-Earthquake-Nov-2023", "Nepal-Earthquake-Apr-2015"]
    assert ids("Hazards in Nepal") == ids("nepal") and ids("nepal flood") == ["Nepal-Floods-Sept-2024"]
    assert ids("libia") == ids("derna") == ["Libya-Floods-Sept-2023"]
    assert ids("glacial lake") == ["India-Floods-Oct-2023"]
    assert ids("pakistan") == ["pakistan-flooding22"]  # omit incidental cross-border coverage
    assert set(ids("usa", "Fire")) >= {"Maui-Hawaii-fires-Aug-23", "WildFires-LosAngeles-Jan-2025"}
    assert ids("atlantis") == [] and len(ids("")) == 55
    dates = [e.start for e in c.search("")]
    assert dates == sorted(dates, reverse=True)
    assert [e.id for e in c.near(36.2, 36.16)] == ["Kahramanmaras-turkey-earthquake-23"]


def test_new_events_come_from_the_live_list(world):
    table = ss.find_events("libya", live=True)
    assert list(table.id) == ["Libya-Flooding-Aug-2026", "Libya-Floods-Sept-2023"]
    assert table.iloc[0].countries == "Libya" and table.iloc[0].hazard == "Flood" and table.iloc[0].date == "2026-08-09"
    n = len(world)
    ss.find_events("nepal")
    assert len(world) == n  # the list is asked only once


def test_older_events_work_when_the_live_list_is_down(monkeypatch):
    def down(*_):
        raise requests.ConnectionError()

    monkeypatch.setattr(E, "_get", down)
    c = E.Catalog(bundled=False)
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
    assert p.event is None
    p.go.click()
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
    from test_geoastra import AREA, Source

    m = ss.super_resolution(source=Source(), folder=str(tmp_path))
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


def test_pakistan_archive_filters_and_real_pair(monkeypatch):
    """The Pakistan index is packaged. No test uses the imagery network."""
    monkeypatch.setattr(E, "_get", lambda *_: pytest.fail("archive requested the network"))
    c = E.Catalog()
    [event] = c.search("  Pakistan  ", "flood")
    assert c.search("PK floods") == c.search("PAK", "Flood") == [event]
    assert not c.search("Pakistan", "Earthquake")
    assert not c.search("Pakistan landslide")
    assert len(c.items(event)) == event.images == 2549
    assert c.spot(event, country="Pakistan") == (67.675129, 26.507831)
    for place, (x, y) in E.SITES[event.id].items():
        bounds = (y - 0.0042, x - 0.0081, y + 0.0042, x + 0.0081)
        first, second = E.choose(c.scenes(event, bounds, "Pakistan"))
        assert first["key"] == "1040010076369100 2022-04-28"
        assert second["key"] == ("10300100D9410100" if "Village" in place else "10300100D9316B00") + " 2022-09-03"
        for scene in (first, second):
            assert scene["centre"] and scene["cloud"] == 0
            assert c.country("Pakistan").covers(scene["items"][0]["geom"])
    with pytest.raises(ValueError, match="location"):
        c.spot(event, (74.3, 31.5), "Pakistan")
    with pytest.raises(ValueError, match="coverage"):
        c.spot(event, country="Libya")
    assert not c.scenes(event, bounds, "Libya")
    assert E.choose([{**first, "centre": False}, {**second, "centre": False}]) == (None, None)


def test_country_mask_in_preview_and_download(world, tmp_path):
    c = E.catalog()
    event = c.search("libya")[0]
    bounds = (LAT - 0.004, LON - 0.004, LAT + 0.004, LON + 0.004)
    boundary = box(LON - 1, LAT - 1, LON, LAT + 1)
    t, w, h, _ = E.view_grid(bounds, 256, 256)
    first, _ = E.choose(c.scenes(event, bounds))
    a = E.read(first["items"], "EPSG:3857", t, w, h, boundary)
    assert a[3, :, :125].all() and not a[:, :, 130:].any()
    path = tmp_path / "cut.tif"
    E.save_view(first, bounds, path, boundary=boundary)
    with rasterio.open(path) as f:
        assert f.dataset_mask()[:, :f.width // 4].all()
        assert not f.read()[:, :, 3 * f.width // 4:].any()
        assert not f.dataset_mask()[:, 3 * f.width // 4:].any()


def test_filter_navigation_clear_and_collapse(world, tmp_path, monkeypatch):
    m = ss.Map(folder=str(tmp_path))
    p = m.events
    reads = []

    def read(items, crs, t, width, height, boundary=None):
        reads.append(items[0]["url"])
        return np.full((4, height, width), 255, "uint8")

    monkeypatch.setattr(E, "read", read)
    p.button.click()
    p.text.value = "Pakistan"
    p.hazard.value = "Flood"
    p.go.click()
    assert len(reads) == 2
    assert len(p.found) == 1 and p.older.disabled and p.newer.disabled
    assert p.event.id == "pakistan-flooding22" and m.base.opacity == 0
    assert m.swipe.left == "Before · 2022-04-28" and m.swipe.right == "After · 2022-09-03"
    p.collapse.click()
    p.minimize.click()
    assert p.box.layout.display == "none" and "ss-folded" in p.bar._dom_classes
    p.minimize.click()
    p.button.click()
    assert p.box.layout.display == "" and "ss-folded" not in p.bar._dom_classes
    assert len(reads) == 2 and p.text.value == "Pakistan"
    p.site.index = 1
    assert np.allclose(m.map.center, [26.549127, 67.623933])
    p.load((31.49, 74.29, 31.51, 74.31), (100, 100))
    assert p.save.disabled and not p._images and not m.swipe.panes and m.base.opacity == 1
    with pytest.raises(ValueError, match="covered view"):
        p.download()
    p.home.click()
    assert len(p._images) == 2 and len(reads) == 4
    p.all.click()
    assert p.event is None and len(p._pins.layers) == 1 and p.list.value is None
    p._pins.layers[0]._click_callbacks(type="click", coordinates=(26.5, 67.67))
    assert p.event.id == "pakistan-flooding22"
    p.hazard.value = "Earthquake"
    assert not p.found and not p._images and not m.swipe.panes and p._pins is None
    assert "No free disaster images" in p.msg.value
    p.older.click()
    assert p.text.value == "Pakistan" and not p.found
    p.clear.click()
    assert not p.text.value and p.hazard.value == "All" and len(p.found) == 56


def test_superseded_async_reads_do_not_restore_old_layers(world, tmp_path, monkeypatch):
    import asyncio
    import threading

    m = ss.Map(folder=str(tmp_path))
    p = m.events
    p.catalog.refresh()
    started = threading.Event()
    release = threading.Event()

    def delayed(*args):
        started.set()
        release.wait(3)
        return np.full((4, 12, 12), 255, "uint8")

    monkeypatch.setattr(E, "read", delayed)

    async def exercise():
        p.text.value = "Pakistan"
        p.hazard.value = "Flood"
        p.go.click()
        assert p._pending is None
        assert await asyncio.to_thread(started.wait, 2)
        job = p._drawing
        p.clear.click()
        release.set()
        await asyncio.gather(job, return_exceptions=True)
        assert p.event is None and not p._images and not m.swipe.panes
        assert not p._cache and m.base.opacity == 1

    asyncio.run(exercise())


def test_dates_on_the_map_and_in_python(world):
    import GeoAstra
    p = GeoAstra.Map().events
    dates = {"start": "2023-09-13", "end": "2023-09-13"}
    table = GeoAstra.find_events("Libya", "flood", **dates)
    assert list(table.id) == ["Libya-Floods-Sept-2023"]
    p.search("Libya", "Flood", **dates)
    assert p.pair[0]["date"] == dates["start"] and p.pair[1] is None
    assert GeoAstra.image(side="after").date == dates["start"]
    assert not p.right.options
    with pytest.raises(ValueError, match="left or right"):
        GeoAstra.image(side="before")
    with pytest.raises(ValueError, match="start date"):
        p.search("Libya", start="2024-10-10", end="2023-10-10")
    with pytest.raises(ValueError, match="year-month-day"):
        GeoAstra.find_events("Libya", start="tomorrow")
    p.clear.click()
    assert p.start.value is p.end.value is None
    assert not p._pixels and not p._images
    with pytest.raises(ValueError, match="No free"):
        p.search("Libya", "Flood", start="2030-01-01")


def test_disaster_inspector_follows_visible_side(world):
    m = ss.Map()
    p = m.events
    p.search("Derna", "Flood")
    m.map.set_trait("bounds", ((LAT - 0.002, LON - 0.002), (LAT + 0.002, LON + 0.002)))
    p.inspect.value = True
    assert m.inspect_button.value
    for lon, date, value in [(LON - 0.001, "2023-07-01", 60), (LON + 0.001, "2023-09-13", 160)]:
        m._inspect(type="click", coordinates=(LAT, lon))
        assert date in m.readout.value and f"red</b> {value}" in m.readout.value
        assert "RGB level" in m.readout.value
    p.mode.value = "Before"
    m._inspect(type="click", coordinates=(LAT, LON + 0.001))
    assert "2023-07-01" in m.readout.value
    assert ss.image().sample(LAT, LON + 0.001)["red"] == 60
    assert ss.image(side="right").sample(LAT, LON + 0.001)["green"] == 160
    assert np.isnan(ss.image().sample(1, 1)["blue"])
    p.close()
    with pytest.raises(ValueError, match="Load"):
        ss.bands()


def test_async_live_dates_and_close(world, monkeypatch):
    import asyncio
    import threading

    async def exercise():
        m = ss.Map()
        p = m.events
        p.search("Libya", "Flood", start="2026-08-01", end="2026-08-12")
        await m.wait()
        assert p.event.id == "Libya-Flooding-Aug-2026" and m.image().date == "2026-08-12"
        assert not m._statuses
        started, release = threading.Event(), threading.Event()
        original = p.catalog.spot

        def stalled(*args, **kwargs):
            started.set()
            release.wait(3)
            return original(*args, **kwargs)

        monkeypatch.setattr(p.catalog, "spot", stalled)
        p.search("Libya", "Flood")
        assert await asyncio.to_thread(started.wait, 2)
        p.close()
        release.set()
        await asyncio.sleep(0.05)
        assert not m._statuses and not p.event and not p._images

    asyncio.run(exercise())


def test_bundled_provider_search_and_footprints(monkeypatch):
    monkeypatch.setattr(E, "_get", lambda *_: pytest.fail("Unexpected network call"))
    monkeypatch.setattr(E, "_catalog", None)
    c = E.catalog()
    assert len(ss.find_events(source="maxar")) == 55
    assert len(ss.find_events(source="Vantor")) == 12
    assert len(ss.find_events("Pakistan", source="Vantor")) == 0
    with pytest.raises(ValueError, match="Vantor"):
        c.search(source="unknown")
    for provider, year in (("Maxar", 2024), ("Vantor", 2026)):
        [e] = c.search("Nepal","Flood",source=provider)
        assert e.start.year == year
        assert len(c.items(e)) == e.images and not e.missing
        lon, lat = c.spot(e, country="Nepal", fast=True)
        scenes = c.scenes(e, (lat-.002,lon-.003,lat+.002,lon+.003), country="Nepal")
        assert all(E.choose(scenes))


def test_typing_filters_without_fetching_or_moving_map(world, tmp_path, monkeypatch):
    m = ss.Map(folder=tmp_path)
    p = m.events
    p.button.click()
    assert p._pins is None
    p.source.value = "Maxar"
    p.text.value = "Pakistan"
    p.hazard.value = "Flood"
    assert len(p.found) == 1 and not p.event and p._pixels is None
    assert p.filters.layout.display == "" and p.selected.layout.display == "none"
    p.text.value = "Libya"
    p.source.value = "Vantor"
    assert [x.id for x in p.found] == ["Libya-Flooding-Aug-2026"]
    assert p.event is None
    p.list.value = p.found[0].id
    assert p.event and p.event.source == "Vantor"
    assert p.filters.layout.display == "none" and p.selected.layout.display == ""
    p.back.click()
    assert p.filters.layout.display == "" and p.source.value == "Vantor"
    assert p.text.value == "Libya"
    p.clear.click()
    assert p.source.value == "All" and not p._pins


def test_enter_filter_back_and_cached_result(world, tmp_path, monkeypatch):
    m = ss.Map(folder=tmp_path)
    p = m.events
    p.button.click()
    assert p.newer.layout.display == p.older.layout.display == "none"
    p.source.value = "Maxar"
    p.hazard.value = "Flood"
    p.go.click()
    assert p.event is None and len(p.found) > 1 and not p._images
    p.text.value = "Libya "
    assert p.text.value.endswith(" ") and p.navigation.layout.display == "none"
    p.text._handle_custom_msg({"event": "submit"}, [])
    assert p.event.source == "Maxar" and p.about.layout.display != "none"
    assert p.filters.layout.display == "none" and "Libya" in p.about.value
    before = p._images["Before"]
    p.back.click()
    p.go.click()
    assert p._images["Before"] is before
    p.back.click()
    p.clear.click()
    monkeypatch.setattr(E, "read", lambda *args: pytest.fail("Repeated a cached read"))
    p.search("Libya", "Flood", source="Maxar")
    assert "cache" in p.msg.value and not p.save.disabled


def test_preview_stays_display_only_on_network_failure(world, tmp_path, monkeypatch):
    import asyncio
    import threading

    m = ss.Map(folder=tmp_path)
    p = m.events
    release = threading.Event()

    def unavailable(*args):
        release.wait(4)
        raise ValueError("Read timed out")

    monkeypatch.setattr(E, "read", unavailable)
    monkeypatch.setattr(E, "overview", lambda *args: E.picture(np.full((4, 10, 10), 255, "uint8")))

    async def exercise():
        p.search("Pakistan", "Flood", source="Maxar")
        try:
            for _ in range(120):
                if "Preview" in p.title.value:
                    break
                await asyncio.sleep(.025)
            assert "Preview" in p.title.value and p.save.disabled
        finally:
            release.set()
        await m.wait()
        assert "Preview only" in p.msg.value
        assert len(p._images) == 2 and not p._pixels and p.save.disabled
        with pytest.raises(ValueError):
            p.image()
        with pytest.raises(ValueError):
            p.download()
        p.close()
        assert not p._images and not m._statuses

    asyncio.run(exercise())


def test_same_phase_notice_and_comparison(world, tmp_path):
    p = ss.Map(folder=str(tmp_path)).events
    p.search("Libya", "Flood", start="2023-09-13", end="2023-09-20")
    assert "Both images marked post-event" in p.phase.value
    assert p.mode in p.pick_box.children and p.mode.layout.display == ""
    assert p.left.description == "Earlier" and "Mean RGB difference" in p.delta.value
    p.mode.value = "Before"
    assert p._images["Before"].visible and not p._images["After"].visible
    p.mode.value = "After"
    assert p._images["After"].visible and not p._images["Before"].visible
    p.close()
    assert not p.delta.value
    p.search("Libya", "Flood")
    assert not p.phase.value and "Mean RGB difference" in p.delta.value


def test_joint_visibility_only():
    from geoastra.event_ui import EventPanel
    a = np.full((4, 256, 7), 255, "uint8")
    b = a.copy()
    b[:, 128:] = 0
    assert "Identical RGB on 896" in EventPanel._difference(a, b)
    b[0, :128] = 0
    assert "85.0 / 255" in EventPanel._difference(a, b)
    a[3, :128] = 0
    assert "No shared" in EventPanel._difference(a, b)


def test_drone_and_disaster_layers_are_exclusive(world, tmp_path):
    from test_drone import mosaic

    m = ss.Map(folder=tmp_path)
    m.events.open("Libya-Floods-Sept-2023")
    assert m.base.opacity == 0
    m.preview_drone(mosaic(tmp_path / "flight.tif", alpha=True))
    drone = m._layers["Drone preview"]
    assert m.base.opacity == 1 and drone.visible and not m.events._images
    m.events.open("Libya-Floods-Sept-2023")
    assert not drone.visible
    m.events.close()
    m.fit_area()
    assert drone.visible and m.base.opacity == 1 and m.map.zoom > 17

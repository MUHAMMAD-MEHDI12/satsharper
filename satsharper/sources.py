"""Where the images and the places come from."""
import numpy as np
import rasterio
from rasterio.warp import transform_bounds

from ._version import __version__
from .core import bounds_of, make_grid, read_low_res

COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
CLOUD = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
BANDS = ["B4", "B3", "B2", "B8"]            # red, green, blue, near-infrared


def search_place(text, limit=6):
    """Place name, or "latitude, longitude" -> [(name, lat, lon, (south, west, north, east) or None)]"""
    import re, requests
    text = text.strip()
    if not text:
        raise ValueError("Write a place name, for example: Shishper Glacier, Hunza.")
    n = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)", text)
    if n:
        la, lo = float(n[1]), float(n[2])
        if not (-90 <= la <= 90 and -180 <= lo <= 180):
            raise ValueError("Write latitude first, then longitude. Example: 36.40, 74.55")
        return [(f"{la:.5f}, {lo:.5f}", la, lo, None)]
    head = {"User-Agent": f"satsharper/{__version__} (student research tool)", "Accept-Language": "en"}
    found, reached = [], False
    try:
        r = requests.get("https://nominatim.openstreetmap.org/search", timeout=15, headers=head,
                         params={"q": text, "format": "jsonv2", "limit": limit})
        r.raise_for_status()
        reached = True
        for p in r.json():
            s, no, w, e = map(float, p["boundingbox"])
            found.append((p["display_name"], float(p["lat"]), float(p["lon"]), (s, w, no, e)))
    except (requests.RequestException, KeyError, ValueError):
        pass
    if not found:                                       # second service, also OpenStreetMap data
        try:
            r = requests.get("https://photon.komoot.io/api/", timeout=15, headers=head, params={"q": text, "limit": limit, "lang": "en"})
            r.raise_for_status()
            reached = True
            for p in r.json()["features"]:
                q = p["properties"]; lo, la = p["geometry"]["coordinates"][:2]
                name = ", ".join(dict.fromkeys(str(q[k]) for k in ("name", "city", "state", "country") if q.get(k)))
                x = q.get("extent")                     # west, north, east, south
                found.append((name, la, lo, (x[3], x[0], x[1], x[2]) if x else None))
        except (requests.RequestException, KeyError, ValueError):
            pass
    if not reached:
        raise ValueError("The search service did not answer. Please try again, or write latitude, longitude.")
    if not found:
        raise ValueError("Nothing was found. Try a shorter name, or add the district or country.")
    return found


class EarthEngine:
    """Sentinel-2 from Google Earth Engine (needs a Google Cloud project)."""
    label = "Copernicus Sentinel-2, Google Earth Engine"

    def __init__(self, ee):
        self.ee = ee

    def find(self, geom, start, end, max_cloud, limit=15):
        """Images that cover the whole area, clearest first."""
        ee = self.ee
        area = ee.Geometry(geom)
        col = (ee.ImageCollection(COLLECTION).filterBounds(area).filterDate(start, end)
               .linkCollection(ee.ImageCollection(CLOUD), ["cs_cdf"]))

        def score(img):
            clear = (img.select("cs_cdf").gte(0.6).unmask(0, False).rename("c")
                     .reduceRegion(ee.Reducer.mean(), area, 30, maxPixels=1e8).get("c"))
            cover = (img.select("B4").mask().unmask(0, False).rename("m")
                     .reduceRegion(ee.Reducer.mean(), area, 30, maxPixels=1e8).get("m"))
            return ee.Feature(None, {"id": img.get("system:index"), "clear": clear, "cover": cover,
                                     "date": img.date().format("YYYY-MM-dd HH:mm")})
        f = (ee.FeatureCollection(col.map(score)).filter(ee.Filter.gte("cover", 0.999))
             .filter(ee.Filter.gte("clear", 1 - max_cloud / 100)).sort("clear", False).limit(limit))
        return [x["properties"] for x in f.getInfo()["features"]]

    def fetch(self, image_id, geom):
        """The original 10 m pixels. No resampling, so the values stay as measured."""
        img = self.ee.Image(f"{COLLECTION}/{image_id}")
        p = img.select("B4").projection().getInfo()
        w, h, t = make_grid(geom, p["crs"], p["transform"])
        raw = self.ee.data.computePixels({
            "expression": img.select(BANDS).unmask(0).toUint16(), "fileFormat": "GEO_TIFF",
            "grid": {"dimensions": {"width": w, "height": h}, "crsCode": p["crs"],
                     "affineTransform": {"scaleX": t.a, "shearX": 0, "translateX": t.c,
                                         "shearY": 0, "scaleY": t.e, "translateY": t.f}}})
        return read_low_res(raw)


class OpenData:
    """Sentinel-2 from Microsoft Planetary Computer. Free, and no login."""
    label = "Copernicus Sentinel-2, Microsoft Planetary Computer"
    API = "https://planetarycomputer.microsoft.com/api"
    GDAL = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="1", GDAL_HTTP_TIMEOUT="60")
    BAD = (0, 1, 3, 8, 9, 10)           # no data, broken, cloud shadow, cloud, high cloud

    def __init__(self):
        import threading
        self.items, self._token, self._time, self._lock = {}, None, 0, threading.Lock()

    def _ask(self, method, url, **k):
        import requests, time
        for i in range(3):
            try:
                r = requests.request(method, url, timeout=60, **k)
                if r.status_code == 429 or r.status_code >= 500:
                    raise requests.HTTPError(str(r.status_code))
                r.raise_for_status()
                return r.json()
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError):
                if i == 2:
                    raise ValueError("The satellite image service did not answer. Please wait a minute and try again.") from None
                time.sleep(2 * (i + 1))

    def _open(self, href):
        import time
        if href.startswith("http"):
            with self._lock:                                          # several threads, but only one asks for the key
                if time.time() - self._time > 1500:
                    self._token = self._ask("GET", self.API + "/sas/v1/token/sentinel-2-l2a")["token"]
                    self._time = time.time()
            href = f"{href}?{self._token}"
        return rasterio.open(href)

    def _clear(self, item, geom):
        from rasterio.windows import from_bounds
        with rasterio.Env(**self.GDAL), self._open(item["assets"]["SCL"]["href"]) as s:
            win = from_bounds(*transform_bounds("EPSG:4326", s.crs, *bounds_of(geom), densify_pts=21), s.transform)
            k = s.read(1, window=win.round_offsets().round_lengths(), boundless=True, fill_value=0)
        if not k.size:
            return 0.0, 0.0
        return float((~np.isin(k, self.BAD)).mean()), float((k != 0).mean())

    def find(self, geom, start, end, max_cloud, limit=15):
        from concurrent.futures import ThreadPoolExecutor
        x0, y0, x1, y1 = map(float, bounds_of(geom))
        box = {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}
        found = self._ask("POST", self.API + "/stac/v1/search", json={
            "collections": ["sentinel-2-l2a"], "intersects": box, "limit": 40,
            "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
            "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}]})["features"]
        newest = {}                      # the same picture can be there twice: keep the newer processing
        for f in found:
            p = f["properties"]
            key = (p["datetime"][:16], p.get("s2:mgrs_tile"))
            if key not in newest or str(p.get("s2:processing_baseline", "")) > str(newest[key]["properties"].get("s2:processing_baseline", "")):
                newest[key] = f
        items = list(newest.values())
        if not items:
            return []

        def look(f):
            try:
                return self._clear(f, geom)
            except rasterio.errors.RasterioError:
                return None
        with ThreadPoolExecutor(8) as pool:
            marks = list(pool.map(look, items))
        if all(k is None for k in marks):
            raise ValueError("The satellite images could not be opened. Please wait a minute and try again.")
        out = []
        for f, k in zip(items, marks):
            if k and k[1] >= 0.999 and k[0] >= 1 - max_cloud / 100:
                self.items[f["id"]] = f
                out.append({"id": f["id"], "clear": k[0], "date": f["properties"]["datetime"][:16].replace("T", " ")})
        return sorted(out, key=lambda i: -i["clear"])[:limit]

    def fetch(self, image_id, geom):
        from rasterio.windows import Window
        from concurrent.futures import ThreadPoolExecutor
        f = self.items[image_id]

        def band(b):
            with rasterio.Env(**self.GDAL), self._open(f["assets"][b]["href"]) as s:
                w, h, t = make_grid(geom, s.crs, s.transform)
                win = Window(round((t.c - s.transform.c) / s.transform.a), round((s.transform.f - t.f) / s.transform.a), w, h)
                return s.read(1, window=win, boundless=True, fill_value=0).astype("float32"), s.crs, t
        try:
            with ThreadPoolExecutor(4) as pool:
                got = list(pool.map(band, ("B04", "B03", "B02", "B08")))
        except rasterio.errors.RasterioError:
            raise ValueError("The image could not be downloaded. Please try again.") from None
        bands, (crs, t) = [g[0] for g in got], got[0][1:]
        a = np.stack(bands)
        empty = (a <= 0).any(axis=0)
        # Since January 2022 (processing 04.00), ESA adds 1000 to every value. Take it away, so all years are the same.
        if float(f["properties"].get("s2:processing_baseline") or 0) >= 4:
            a = np.maximum(a - 1000, 1)
        a[:, empty] = 0
        if not a.any():
            raise ValueError("The image is empty in this area.")
        return a / 10000.0, crs, t

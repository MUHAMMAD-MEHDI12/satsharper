"""Where the images and the places come from."""

import datetime
import numpy as np
import rasterio
from rasterio.warp import transform_bounds

from ._version import __version__
from .core import bounds_of, make_grid, read_low_res

COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
CLOUD = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
BANDS = ["B4", "B3", "B2", "B8"]  # red, green, blue, near-infrared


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
    head = {"User-Agent": f"geoastra/{__version__} (student research tool)", "Accept-Language": "en"}
    found, reached = [], False
    try:
        r = requests.get(
            "https://nominatim.openstreetmap.org/search",
            timeout=15,
            headers=head,
            params={"q": text, "format": "jsonv2", "limit": limit},
        )
        r.raise_for_status()
        reached = True
        for p in r.json():
            s, no, w, e = map(float, p["boundingbox"])
            found.append((p["display_name"], float(p["lat"]), float(p["lon"]), (s, w, no, e)))
    except (requests.RequestException, KeyError, ValueError):
        pass
    if not found:  # second service, also OpenStreetMap data
        try:
            r = requests.get(
                "https://photon.komoot.io/api/",
                timeout=15,
                headers=head,
                params={"q": text, "limit": limit, "lang": "en"},
            )
            r.raise_for_status()
            reached = True
            for p in r.json()["features"]:
                q = p["properties"]
                lo, la = p["geometry"]["coordinates"][:2]
                name = ", ".join(
                    dict.fromkeys(str(q[k]) for k in ("name", "city", "state", "country") if q.get(k))
                )
                x = q.get("extent")  # west, north, east, south
                found.append((name, la, lo, (x[3], x[0], x[1], x[2]) if x else None))
        except (requests.RequestException, KeyError, ValueError):
            pass
    if not reached:
        raise ValueError("The search service did not answer. Please try again, or write latitude, longitude.")
    if not found:
        raise ValueError("Nothing was found. Try a shorter name, or add the district or country.")
    return found


# Retain snow and ice for glacier studies.
BAD = (0, 1, 3, 8, 9, 10)


def calibration(xml: bytes, baseline: str, band_ids=(3, 2, 1, 7)) -> tuple[float, list[float]]:
    """Read L2A metadata by zero-based band_id. Default order is B04, B03, B02, B08."""
    from defusedxml.ElementTree import fromstring
    from xml.etree.ElementTree import ParseError

    try:
        root = fromstring(xml)
        q = float(root.findtext(".//{*}BOA_QUANTIFICATION_VALUE"))
        offsets = {int(e.attrib["band_id"]): float(e.text) for e in root.findall(".//{*}BOA_ADD_OFFSET")}
        values = [offsets[i] for i in band_ids] if offsets or float(baseline) >= 4 else [0.0] * len(band_ids)
        if not np.isfinite([q, *values]).all() or q <= 0:
            raise ValueError()
        return q, values
    except (KeyError, TypeError, ValueError, ParseError) as exc:
        raise ValueError("Missing or invalid Sentinel-2 calibration metadata. Choose another scene.") from exc


def _window(src, win):
    """Read the intersection without reopening a remote COG via a VRT."""
    from rasterio.windows import Window, intersect

    domain = Window(0, 0, src.width, src.height)
    result = np.zeros((int(win.height), int(win.width)), dtype=src.dtypes[0])
    if intersect(win, domain):
        cut = win.intersection(domain)
        i, j = int(cut.row_off - win.row_off), int(cut.col_off - win.col_off)
        result[i : i + int(cut.height), j : j + int(cut.width)] = src.read(1, window=cut)
    return result


class EarthEngine:
    """Sentinel-2 from Google Earth Engine (needs a Google Cloud project)."""

    label = "Copernicus Sentinel-2, Google Earth Engine"

    def __init__(self, ee):
        self.ee = ee

    def find(self, geom, start, end, max_cloud, limit=15):
        """Images that cover the whole area, clearest first."""
        ee = self.ee
        area = ee.Geometry(geom)
        end = (datetime.date.fromisoformat(end) + datetime.timedelta(days=1)).isoformat()
        col = (
            ee.ImageCollection(COLLECTION)
            .filterBounds(area)
            .filterDate(start, end)
            .linkCollection(ee.ImageCollection(CLOUD), ["cs_cdf"])
        )

        def score(img):
            clear = (
                img.select("cs_cdf")
                .gte(0.6)
                .And(self._valid(img))
                .unmask(0, False)
                .rename("c")
                .reduceRegion(ee.Reducer.mean(), area, 30, maxPixels=1e8)
                .get("c")
            )
            cover = (
                img.select("B4")
                .mask()
                .unmask(0, False)
                .rename("m")
                .reduceRegion(ee.Reducer.mean(), area, 30, maxPixels=1e8)
                .get("m")
            )
            return ee.Feature(
                None,
                {
                    "id": img.get("system:index"),
                    "clear": clear,
                    "cover": cover,
                    "date": img.date().format("YYYY-MM-dd HH:mm"),
                },
            )

        f = (
            ee.FeatureCollection(col.map(score))
            .filter(ee.Filter.gte("cover", 0.999))
            .filter(ee.Filter.gte("clear", 1 - max_cloud / 100))
            .sort("clear", False)
            .limit(limit)
        )
        return [x["properties"] for x in f.getInfo()["features"]]

    @staticmethod
    def _valid(img):
        return img.select("SCL").remap(list(BAD), [0] * len(BAD), 1).eq(1)

    def describe(self, image_id):
        return {
            "Collection": COLLECTION,
            "Calibration": "Harmonized reflectance × 10000",
            "Quality": "SCL screening and Cloud Score+ cs_cdf ≥ 0.60",
        }

    def fetch(self, image_id, geom):
        """The original 10 m pixels. No resampling, so the values stay as measured."""
        img = self.ee.Image(f"{COLLECTION}/{image_id}")
        img = img.linkCollection(self.ee.ImageCollection(CLOUD), ["cs_cdf"])
        img = img.updateMask(self._valid(img).And(img.select("cs_cdf").gte(0.6)))
        p = img.select("B4").projection().getInfo()
        w, h, t = make_grid(geom, p["crs"], p["transform"])
        raw = self._pixels(img.select(BANDS), p["crs"], t, w, h)
        return read_low_res(raw, encoding="scaled")

    def fetch_swir(self, image_id, crs, t, shape):
        """Request the same acquisition on the visible grid, using EE's nearest neighbour default."""
        band = self.ee.Image(f"{COLLECTION}/{image_id}").select("B11")
        raw = self._pixels(band, str(crs), t, shape[1], shape[0])
        with rasterio.io.MemoryFile(raw) as data, data.open() as src:
            if src.crs != crs or not src.transform.almost_equals(t) or src.shape != shape:
                raise ValueError("B11 returned on a different grid.")
            swir = src.read(1).astype("float32") / 10000
            swir[swir <= 0] = np.nan
            return swir

    def _pixels(self, image, crs, t, w, h):
        return self.ee.data.computePixels(
            {
                "expression": image.unmask(0).toUint16(),
                "fileFormat": "GEO_TIFF",
                "grid": {
                    "dimensions": {"width": w, "height": h},
                    "crsCode": crs,
                    "affineTransform": {
                        "scaleX": t.a,
                        "shearX": 0,
                        "translateX": t.c,
                        "shearY": 0,
                        "scaleY": t.e,
                        "translateY": t.f,
                    },
                },
            }
        )


class OpenData:
    """Sentinel-2 from Microsoft Planetary Computer. Free, and no login."""

    label = "Copernicus Sentinel-2, Microsoft Planetary Computer"
    API = "https://planetarycomputer.microsoft.com/api"
    GDAL = dict(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_HTTP_MAX_RETRY="1",
        GDAL_HTTP_RETRY_DELAY="1",
        GDAL_HTTP_CONNECTTIMEOUT="6", GDAL_HTTP_TIMEOUT="22",
    )
    BAD = BAD

    def __init__(self):
        import threading

        self.metadata = {}
        self._python_hosts = set()
        self.items, self._token, self._time, self._lock = {}, None, 0, threading.Lock()

    def _ask(self, method, url, **k):
        import requests, time

        for i in range(3):
            try:
                r = requests.request(method, url, timeout=(6, 18), **k)
                if r.status_code == 429 or r.status_code >= 500:
                    raise requests.HTTPError(str(r.status_code))
                r.raise_for_status()
                return r.json()
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError):
                if i == 2:
                    raise ValueError(
                        "The satellite image service did not answer. Please wait a minute and try again."
                    ) from None
                time.sleep(2 * (i + 1))

    def _signed(self, href):
        import time

        if href.startswith("http"):
            with self._lock:  # several threads, but only one asks for the key
                if time.time() - self._time > 1500:
                    self._token = self._ask("GET", self.API + "/sas/v1/token/sentinel-2-l2a")["token"]
                    self._time = time.time()
            href = f"{href}?{self._token}"
        return href

    def _open(self, href):
        from urllib.parse import urlsplit
        from .jobs import checkpoint

        signed = self._signed(href)
        host = urlsplit(signed).hostname if signed.startswith("https://") else None
        if not host or host not in self._python_hosts:
            try:
                return rasterio.open(signed)
            except rasterio.errors.RasterioIOError as exc:
                # Some notebook networks block GDAL's initial range request or
                # use a Python-specific CA bundle. Retry only remote HTTPS assets.
                if not host or not any(message in str(exc).lower() for message in
                                       ("certificate", "not recognized", "range downloading")):
                    raise
        checkpoint()
        try:
            import aiohttp
            import fsspec

            options = {"trust_env": True, "timeout": aiohttp.ClientTimeout(total=25, connect=6)}
            fs = fsspec.filesystem("http", client_kwargs=options, block_size=524288)
            dataset = rasterio.open(signed, opener=fs)
        except (ImportError, OSError, ValueError, rasterio.errors.RasterioError):
            raise rasterio.errors.RasterioIOError("Cannot read imagery over HTTPS. Retry or choose another scene.") from None
        self._python_hosts.add(host)
        return dataset

    def describe(self, image_id):
        return dict(self.metadata.get(image_id, {}))

    def _calibration(self, item):
        import requests

        baseline = item["properties"].get("s2:processing_baseline")
        asset = item["assets"].get("product-metadata", {}).get("href")
        if not baseline or not asset:
            raise ValueError("Missing processing baseline or product metadata. Select another scene.")
        try:
            response = requests.get(self._signed(asset), timeout=30)
            response.raise_for_status()
        except requests.RequestException:
            raise ValueError("Unable to read product metadata. Retry the scene download.") from None
        q, offsets = calibration(response.content, baseline)
        self.metadata[item["id"]] = {
            "Collection": "sentinel-2-l2a",
            "Processing baseline": baseline,
            "Quantification": q,
            "BOA offsets RGB-NIR": offsets,
            "Quality": "SCL excludes 0, 1, 3, 8, 9, 10",
        }
        if "B11" in item["assets"]:
            try:
                _, (offset,) = calibration(response.content, baseline, (11,))
                self.metadata[item["id"]]["B11 offset"] = offset
            except ValueError:
                pass  # Never guess SWIR calibration from a visible band.
        return q, offsets

    def fetch_swir(self, image_id, crs, t, shape):
        """Align native 20 m B11 to this 10 m crop, without creating new SWIR detail."""
        from rasterio.warp import reproject

        info = self.metadata[image_id]
        q, offset = info["Quantification"], info["B11 offset"]
        asset = self.items[image_id]["assets"]["B11"]["href"]
        raw = np.zeros(shape, dtype="float32")
        with rasterio.Env(**self.GDAL), self._open(asset) as src:
            reproject(rasterio.band(src, 1), raw, src_nodata=0, dst_crs=crs,
                      dst_transform=t, dst_nodata=0, resampling=rasterio.enums.Resampling.nearest)
        raw[raw == 0] = np.nan
        raw += offset
        raw /= q
        raw[raw <= 0] = np.nan
        return raw

    def _clear(self, item, geom):
        from rasterio.windows import from_bounds

        with rasterio.Env(**self.GDAL), self._open(item["assets"]["SCL"]["href"]) as s:
            win = from_bounds(
                *transform_bounds("EPSG:4326", s.crs, *bounds_of(geom), densify_pts=21), s.transform
            )
            from rasterio.features import geometry_mask
            from rasterio.warp import transform_geom

            win = win.round_offsets().round_lengths()
            k = _window(s, win)
            mask = geometry_mask(
                [transform_geom("EPSG:4326", s.crs, geom)],
                out_shape=k.shape,
                transform=s.window_transform(win),
                invert=True,
            )
            k = k[mask]
        if not k.size:
            return 0.0, 0.0
        return float((~np.isin(k, self.BAD)).mean()), float((k != 0).mean())

    def find(self, geom, start, end, max_cloud, limit=15):
        from concurrent.futures import ThreadPoolExecutor

        x0, y0, x1, y1 = map(float, bounds_of(geom))
        box = {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}
        found = self._ask(
            "POST",
            self.API + "/stac/v1/search",
            json={
                "collections": ["sentinel-2-l2a"],
                "intersects": box,
                "limit": 40,
                "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
                "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}],
            },
        )["features"]
        newest = {}  # the same picture can be there twice: keep the newer processing
        for f in found:
            p = f["properties"]
            key = (p["datetime"][:16], p.get("s2:mgrs_tile"))
            if key not in newest or str(p.get("s2:processing_baseline", "")) > str(
                newest[key]["properties"].get("s2:processing_baseline", "")
            ):
                newest[key] = f
        items = list(newest.values())
        if not items:
            return []

        def look(f):
            try:
                return self._clear(f, geom)
            except rasterio.errors.RasterioError:
                return None

        from .jobs import checkpoint

        marks = []
        with ThreadPoolExecutor(6) as pool:
            for j in range(0, len(items), 6):
                checkpoint()
                marks.extend(pool.map(look, items[j : j + 6]))
                if sum(m == (1.0, 1.0) for m in marks) >= limit:
                    break
        if all(k is None for k in marks):
            raise ValueError("The satellite images could not be opened. Please wait a minute and try again.")
        out = []
        for f, k in zip(items, marks):
            if k and k[1] >= 0.999 and k[0] >= 1 - max_cloud / 100:
                self.items[f["id"]] = f
                out.append(
                    {"id": f["id"], "clear": k[0], "date": f["properties"]["datetime"][:16].replace("T", " ")}
                )
        return sorted(out, key=lambda i: (i["clear"], i["date"]), reverse=True)[:limit]

    def fetch(self, image_id, geom):
        from rasterio.windows import Window
        from rasterio.warp import reproject
        from concurrent.futures import ThreadPoolExecutor

        f = self.items[image_id]

        def band(b):
            with rasterio.Env(**self.GDAL), self._open(f["assets"][b]["href"]) as s:
                w, h, t = make_grid(geom, s.crs, s.transform)
                win = Window(round((t.c - s.transform.c) / 10), round((s.transform.f - t.f) / 10), w, h)
                return _window(s, win).astype("float32"), s.crs, t

        try:
            with ThreadPoolExecutor(5) as pool:
                meta = pool.submit(self._calibration, f)
                got = list(pool.map(band, ("B04", "B03", "B02", "B08")))
                q, offsets = meta.result()
            crs, t = got[0][1:]
            if any(c != crs or tr != t or a.shape != got[0][0].shape for a, c, tr in got):
                raise ValueError("Spectral bands are misaligned. Choose another scene.")
            a = np.stack([g[0] for g in got])
            scl = np.zeros(a.shape[-2:], dtype="uint8")
            with rasterio.Env(**self.GDAL), self._open(f["assets"]["SCL"]["href"]) as src:
                reproject(
                    rasterio.band(src, 1),
                    scl,
                    dst_crs=crs,
                    dst_transform=t,
                    resampling=rasterio.enums.Resampling.nearest,
                    dst_nodata=0,
                )
        except (rasterio.errors.RasterioError, OSError, KeyError):
            raise ValueError(
                "Could not download bands and quality labels. Retry or choose another scene."
            ) from None
        empty = (a == 0).any(axis=0) | np.isin(scl, self.BAD)
        a += np.asarray(offsets, dtype="float32")[:, None, None]
        a /= q
        a[:, empty | (a <= 0).any(axis=0)] = 0
        if not a.any():
            raise ValueError("No usable reflectance after masking. Try another date.")
        return a, crs, t

"""Free high-resolution images of disasters: Maxar Open Data (2015-2025) and Vantor Open Data (2026 onwards).

Maxar became Vantor in 2025. Both give RGB images of about 0.3 to 1 m, licensed CC BY-NC 4.0.
There is no screen code here."""

import datetime
import gzip
import json
import re
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from importlib.resources import files
from urllib.parse import urljoin
from functools import lru_cache

import numpy as np
import rasterio
import shapely

from .core import Affine
from .jobs import checkpoint

VANTOR = "https://vantor-opendata.s3.amazonaws.com/events/catalog.json"
MAXAR = (  # footprints of the older events, kept by the open-source project opengeos/maxar-open-data
    "https://raw.githubusercontent.com/opengeos/maxar-open-data/master/datasets/{}.geojson",
    "https://cdn.jsdelivr.net/gh/opengeos/maxar-open-data@master/datasets/{}.geojson",
)
LICENSE = "Image © Maxar / Vantor Open Data, CC BY-NC 4.0"
HAZARDS = {
    "Flood": "flood floods flooding glof inundation",
    "Earthquake": "earthquake earthquakes quake quakes",
    "Storm": "storm storms cyclone hurricane typhoon tornado",
    "Fire": "fire fires wildfire wildfires",
    "Volcano": "volcano volcanic eruption",
    "Landslide": "landslide landslides debris mudslide",
    "Explosion": "explosion blast",
    "Other": "",
}
ALIASES = {
    "pk": "pakistan",
    "pak": "pakistan",
    "usa": "united states",
    "us": "united states",
    "america": "united states",
    "turkiye": "turkey",
    "burma": "myanmar",
    "drc": "dr congo",
    "congo": "dr congo",
    "tibet": "tibet",
    "uk": "united kingdom",
    "philippine": "philippines",
}
# Manually inspected pairs. Coordinates are longitude, latitude. These are viewpoints, not inundation masks.
SITES = {
    "pakistan-flooding22": {
        "Sindh · Village": (67.675129, 26.507831),
        "Sindh · Canal": (67.623933, 26.549127),
    }
}
# Places worth opening first for new events, from public reports. The first one with clear images is used.
SPOTS = {
    "Nepal-Flooding-Aug-2026": [  # Bhote Koshi and Trishuli valley, Rasuwa
        (85.378, 28.279),  # Rasuwagadhi, the border
        (85.340, 28.163),  # Syabrubesi
        (85.148, 27.923),  # Trishuli Bazar
    ],
}
MORE_WORDS = {"Nepal-Flooding-Aug-2026": "rasuwa rasuwagadhi trishuli bhote koshi lhende langtang glacier collapse avalanche"}
SKIP = {"in", "of", "the", "and", "hazard", "hazards", "disaster", "disasters", "event", "events", "image", "images"}
MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
GDAL = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    GDAL_HTTP_MAX_RETRY="1",
    GDAL_HTTP_RETRY_DELAY="1",
    GDAL_HTTP_CONNECTTIMEOUT="6", GDAL_HTTP_TIMEOUT="22",
    GDAL_HTTP_MULTIRANGE="YES",
    GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
    GDAL_INGESTED_BYTES_AT_OPEN="65536",
)
MAX_TILES = 40  # image files opened for one side of one view


@lru_cache(maxsize=1500)
def _plain(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _data(name):
    return json.loads(gzip.decompress(files(__package__).joinpath("data", name).read_bytes()))


def _get(url, timeout=18):
    import requests

    r = requests.get(url, timeout=(6, timeout))
    r.raise_for_status()
    return r.json()


def date_range(start=None, end=None):
    """Parse inclusive calendar dates once, including dates from widget pickers."""
    def parse(value):
        if value is None:
            return None
        if isinstance(value, datetime.datetime):
            return value.date()
        try:
            return datetime.date.fromisoformat(str(value))
        except ValueError:
            raise ValueError("Use dates like 2026-08-01 (year-month-day).") from None

    a, b = parse(start), parse(end)
    if a and b and a > b:
        raise ValueError("The start date must be on or before the end date.")
    return a, b


def _limits(start, end):
    a, b = date_range(start, end)
    return (a or datetime.date.min).isoformat(), (b or datetime.date.max).isoformat()


class Event:
    """One disaster. date is the first day; only year and month when the exact day is not known."""

    def __init__(self, id, title, hazard, date, countries, area, words="", spot=None, **more):
        self.id, self.title, self.hazard, self.date = id, title, hazard, date
        self.countries, self.area, self.spot = countries, area, spot
        self.images, self.first, self.last = more.get("images"), more.get("first"), more.get("last")
        self.about, self.links, self.source = more.get("about", ""), more.get("links"), more.get("source", "Maxar")
        self._items = self._index = None
        self._lock = threading.Lock()
        self.missing = 0
        names = " ".join(countries)
        self.words = set(_plain(f"{id} {title} {names} {words} {hazard} {HAZARDS.get(hazard, '')}").split())

    @property
    def start(self):
        return datetime.date.fromisoformat(self.date if len(self.date) == 10 else self.date + "-01")

    @property
    def when(self):
        return self.start.strftime("%d %b %Y" if len(self.date) == 10 else "%b %Y")

    def __repr__(self):
        return f"<Event {self.date} {self.title} ({', '.join(self.countries)})>"


class Catalog:
    """All events, newest first."""

    def __init__(self, *, bundled=True):
        self._countries = None
        self.note = ""
        self.events = [
            Event(**{**e, "area": shapely.from_geojson(json.dumps(e["area"]))}) for e in _data("maxar_events.json.gz")
        ]
        self._archive = {}
        self._records = {}
        self._collections = set()
        if bundled:
            snapshot = _data("archive.json.gz")
            self._archive = snapshot["maxar"]
            for url, collection, rows in snapshot["vantor"]:
                event = self._vantor(collection, url)
                self._collections.add(url)
                self._records[event.id] = dict(zip(event.links, rows))
                event.links = list(self._records[event.id])
                event.images = len(event.links)
                self.events.append(event)
            self.events.sort(key=lambda e: e.start, reverse=True)
        self._live = False
        self._refresh_lock = threading.Lock()

    # ---------------- the list ----------------
    def country(self, name):
        """The outline of a country (Natural Earth), or None."""
        if self._countries is None:
            self._countries = {
                k: shapely.from_geojson(json.dumps(v)) for k, v in _data("countries.json.gz").items()
            }
        return self._countries.get(name)

    def boundary(self, name):
        if not name:
            return None
        boundary = self.country(name)
        if boundary is None:
            raise ValueError(f"No boundary is available for {name}. Clear the country filter to view the full event.")
        if not shapely.is_prepared(boundary):
            shapely.prepare(boundary)
        return boundary

    def _where(self, boxes):
        """Countries under the centres of these boxes, the most common first."""
        self.country("")
        b = np.asarray(boxes)
        xy = (b[:, :2] + b[:, b.shape[1]//2:b.shape[1]//2 + 2]) / 2
        count = {}
        for name, shape in self._countries.items():
            n = int(np.count_nonzero(shapely.contains_xy(shape, *xy.T)))
            if n:
                count[name] = n
        total = sum(count.values())
        return {k: round(v / total, 2) for k, v in sorted(count.items(), key=lambda x: -x[1]) if v / total >= 0.02}

    def refresh(self):
        """Add the newest events from the live Vantor catalog. Runs once; the older events never need it."""
        with self._refresh_lock:
            checkpoint()
            self._refresh()

    def _refresh(self):
        import requests

        if self._live:
            return
        try:
            links = list(dict.fromkeys(urljoin(VANTOR, x["href"]) for x in _get(VANTOR)["links"]
                                       if x.get("rel") == "child"))
            links = [u for u in links if u not in self._collections]
        except (requests.RequestException, ValueError, KeyError):
            self.note = "Live updates unavailable. Showing saved events, including older events."
            return

        def one(url):
            try:
                return self._vantor(_get(url), url)
            except (requests.RequestException, ValueError, KeyError, IndexError, TypeError):
                return None

        with ThreadPoolExecutor(8) as pool:
            new = list(pool.map(one, links))
        self.note = f"{new.count(None)} new events did not open." if None in new else ""
        self._collections.update(url for url, e in zip(links, new) if e)
        known = {e.id for e in self.events}
        merged = self.events + [e for e in new if e and e.id not in known]
        self.events = sorted(merged, key=lambda e: e.start, reverse=True)
        self._live = None not in new

    def _vantor(self, c, url):
        from urllib.parse import urljoin

        id = c["id"]
        words = id.replace("_", "-").split("-")
        while words and (words[-1].isdigit() or words[-1].lower()[:3] in MONTHS):
            words.pop()
        found = set(_plain(id).split())
        hazard = next((h for h, w in HAZARDS.items() if found & set(w.split())), "Other")
        boxes = c["extent"]["spatial"]["bbox"]
        each = boxes[1:] or boxes  # the first box covers all images
        span = c["extent"]["temporal"]["interval"][0]
        date = str(c.get("odp:event_date") or "")[:10]
        if not date:
            m = re.search(r"([A-Za-z]{3})[a-z]*-(\d{4})$", id)
            date = f"{m[2]}-{MONTHS.index(m[1].lower()) + 1:02d}" if m and m[1].lower() in MONTHS else str(span[1])[:10]
        items = list(dict.fromkeys(urljoin(url, x["href"]) for x in c["links"] if x.get("rel") == "item"))
        return Event(
            id,
            " ".join(words),
            hazard,
            date,
            self._where(each),
            shapely.union_all([shapely.box(*b[:2], *b[-2:]) if len(b) == 4 else shapely.box(b[0], b[1], b[3], b[4]) for b in each]),
            images=len(items),
            first=str(span[0])[:10],
            last=str(span[1])[:10],
            about=c.get("description") or "",
            links=items,
            source="Vantor",
            words=MORE_WORDS.get(id, ""),
        )

    # ---------------- search ----------------
    def search(self, text="", hazard=None, *, start=None, end=None, source="All"):
        """Events for a country, a hazard or both: "nepal", "flood", "nepal flood". Newest first.
        Ignore incidental coverage of neighbours when the user names a country."""
        first, last = _limits(start, end)
        source = (source or "All").strip().title()
        if source not in ("All", "Maxar", "Vantor"):
            raise ValueError("Choose All, Maxar or Vantor.")
        if hazard:
            hazard = str(hazard).strip().title()
        words = [w for t in self._spell(text).split() if t not in SKIP for w in ALIASES.get(t, t).split()]
        main = self.named(text)

        def matches(e):
            if not main:
                return True
            if main not in e.countries:
                return False
            # A cross-border event can explicitly name multiple countries (e.g. Turkey and Syria).
            return main == next(iter(e.countries)) or f" {_plain(main)} " in f" {_plain(e.title)} "

        return [
            e for e in self.events
            if (source == "All" or e.source == source) and (hazard in (None, "All") or e.hazard == hazard)
            and (not e.first or e.first <= last) and (not e.last or e.last >= first)
            and matches(e) and all(self._has(e, w) for w in words)
        ]

    def _spell(self, text):
        """Correct small spelling mistakes: libia -> libya. A word that is not known stays as it is."""
        from difflib import get_close_matches

        self.country("")
        countries = {word for name in self._countries for word in _plain(name).split()}
        known = {w for e in self.events for w in e.words if len(w) > 3} | set(ALIASES)
        fix = lambda t: (get_close_matches(t, known, 1, 0.8) or [t])[0]
        skip = lambda t: len(t) < 5 or t in countries or t in SKIP or any(w.startswith(t) for w in known)
        return " ".join(t if skip(t) else fix(t) for t in _plain(text).split())

    @staticmethod
    def _has(e, w):
        return w in e.words or (len(w) >= 4 and any(x.startswith(w) for x in e.words))

    def named(self, text):
        """The country in the text, if there is one."""
        words = " ".join(ALIASES.get(t, t) for t in self._spell(text).split())
        names = set(self._countries) | {n for e in self.events for n in e.countries}
        return next((n for n in sorted(names, key=len, reverse=True) if f" {_plain(n)} " in f" {words} "), None)

    def near(self, lat, lon, box=None):
        """Events with images at a place, or inside a box (south, west, north, east)."""
        here = shapely.Point(lon, lat).buffer(0.03)
        hits = [e for e in self.events if e.area.intersects(here)]
        if not hits and box and max(box[2] - box[0], box[3] - box[1]) < 6:
            hits = [e for e in self.events if e.area.intersects(shapely.box(box[1], box[0], box[3], box[2]))]
        return hits

    # ---------------- the images of one event ----------------
    def items(self, event):
        """Every image file of an event: [{key, date, geom, url, gsd, cloud, km2, cell, before}]"""
        if event._items is not None:
            return event._items
        with event._lock:
            checkpoint()
            return self._load_items(event)

    def _load_items(self, event):
        import requests

        if event._items is not None:
            return event._items
        if event.links is not None:
            records = self._records.get(event.id, {})
            raw = [self._record(records[url]) for url in event.links if url in records]
            pending = [u for u in event.links if u not in records]
            with ThreadPoolExecutor(16) as pool:
                for offset in range(0, len(pending), 32):
                    checkpoint()
                    raw.extend(pool.map(self._stac, pending[offset:offset + 32]))
            out = [r for r in raw if r]
            event.missing = len(raw) - len(out)
            if not out:
                raise ValueError("The images of this event did not open. Please wait a minute and try again.")
        elif event.id in self._archive:
            rows = []
            for part, offset, count in self._archive[event.id]:
                checkpoint()
                rows.extend(_data(f"footprints-{part:02}.json.gz")[offset:offset+count])
            geometries = shapely.from_geojson([r[2] for r in rows])
            invalid = ~shapely.is_valid(geometries)
            geometries[invalid] = shapely.make_valid(geometries[invalid])
            out = [dict(key=f"{r[0]} {r[1]}", date=r[1], geom=g, url=r[3], gsd=float(r[4] or .5),
                        cloud=float(r[5] or 0), km2=float(r[6] or 0), cell=r[7])
                   for r, g in zip(rows, geometries)]
        else:
            if event.id == "pakistan-flooding22":
                table = _data("pakistan-flooding22.json.gz")
            else:
                for n, address in enumerate(MAXAR):
                    checkpoint()
                    try:
                        table = _get(address.format(event.id), 20)
                        break
                    except (requests.RequestException, ValueError):
                        if n == len(MAXAR) - 1:
                            raise ValueError(
                                "The image list of this event did not open. Please wait a minute and try again."
                            ) from None
            out = []
            for f in table["features"]:
                p = f["properties"]
                if p.get("visual"):
                    day = p["datetime"][:10]
                    out.append(
                        dict(
                            key=f"{p['catalog_id']} {day}",
                            date=day,
                            geom=shapely.make_valid(shapely.from_geojson(json.dumps(f["geometry"]))),
                            url=p["visual"],
                            gsd=float(p.get("gsd") or 0.5),
                            cloud=float(p.get("tile:clouds_percent") or 0),
                            km2=float(p.get("tile:data_area") or 0),
                            cell=f"{p.get('utm_zone')}/{p.get('quadkey')}",
                        )
                    )
        if not out:
            raise ValueError("There are no RGB images for this event.")
        start = event.start.isoformat()
        for i in out:
            i["before"] = i.get("before", i["date"] < start)
        event._items = sorted(out, key=lambda i: i["date"])
        return event._items

    @staticmethod
    def _stac(url):
        import requests

        try:
            return Catalog._record(_get(url))
        except (requests.RequestException, ValueError, KeyError, TypeError):
            return None

    @staticmethod
    def _record(s):
        try:
            p = s["properties"]
            g = shapely.make_valid(shapely.from_geojson(json.dumps(s["geometry"])))
            out = dict(
                key=s["id"],
                date=p["datetime"][:10],
                geom=g,
                url=s["assets"]["visual"]["href"],
                gsd=float(p.get("pan_gsd") or p.get("gsd") or 0.5),
                cloud=float(p.get("eo:cloud_cover") or 0),
                km2=0.0,
                cell=None,
            )
            phase = str(p.get("phase") or "").lower()
            if phase.startswith(("pre", "post")):
                out["before"] = phase.startswith("pre")
            return out
        except (ValueError, KeyError, TypeError):
            return None

    def _query(self, event, shape):
        """Build the footprint index once. Preserve archive order for reproducible mosaics."""
        items = self.items(event)
        if event._index is None or event._index[0] is not items:
            event._index = (items, shapely.STRtree([i["geom"] for i in items]))
        hits = event._index[1].query(shape, predicate="intersects")
        return [items[k] for k in sorted(hits)]

    def spot(self, event, at=None, country=None, *, start=None, end=None, fast=False):
        """Pick a shared (lon, lat) inside the filter. Never move an explicit location to another site."""
        inside = self.boundary(country)

        first, last = _limits(start, end)

        def phases(point):
            p = shapely.Point(point)
            if inside is not None and not inside.covers(p):
                return set()
            return {i["before"] for i in self._query(event, p) if first <= i["date"] <= last}

        if at is not None:
            if not phases(at):
                raise ValueError("There is no image at this location inside the selected area.")
            return tuple(at)
        for point in SITES.get(event.id, {}).values():
            if len(phases(point)) == 2:
                return point
        if event.spot and len(phases(event.spot)) == 2:
            return tuple(event.spot)
        pool = [i for i in self.items(event) if first <= i["date"] <= last]
        if inside is not None:
            # Most footprints are fully inside. Only intersect actual border cells.
            pool = [i if inside.covers(i["geom"]) else {**i, "geom": inside.intersection(i["geom"])}
                    for i in self._query(event, inside) if first <= i["date"] <= last]
            pool = [i for i in pool if i["geom"].area > 0]
        if not pool:
            raise ValueError(f"No image coverage in {country or 'this area'} for these dates. Try a wider range.")
        pairs = []
        if pool[0]["cell"]:  # Maxar: a regular grid of about 5 km cells
            cells = {}
            for i in pool:
                cells.setdefault(i["cell"], ([], []))[i["before"]].append(i)
            for after, before in cells.values():
                if after and before:
                    a = min(after, key=lambda i: (i["cloud"] > 10, -i["km2"], i["cloud"]))
                    b = min(before, key=lambda i: (i["cloud"] > 10, -i["km2"], i["cloud"]))
                    pairs.append((a, b))
        else:
            return self._strips(event, pool, fast)
        best, size = None, 0
        middle = np.median([shapely.get_coordinates(p[0]["geom"]).mean(0) for p in pairs], axis=0) if pairs else None
        for a, b in pairs:
            common = a["geom"].intersection(b["geom"])
            if common.area:
                x, y = shapely.get_coordinates(common).mean(0)
                score = common.area * (1 - max(a["cloud"], b["cloud"]) / 100) ** 2
                score /= 1 + np.hypot(x - middle[0], y - middle[1]) * 0.5  # prefer the centre of the images
                if score > size:
                    best, size = common, score
        if best is None:
            best = min(pool, key=lambda i: (i["cloud"], -i["geom"].area))["geom"]
        p = best.centroid if best.contains(best.centroid) else best.representative_point()
        return p.x, p.y

    def _strips(self, event, pool, fast=False):
        """Vantor images are long strips. The company points its satellites at the damage, so the place that most
        images share is a good place. The cloud number is for the whole strip, so the cloud is checked at the place."""
        side = lambda k: [i for i in pool if i["before"] == k]
        before, after = side(True), side(False)
        places = list(SPOTS.get(event.id, []))
        x0, y0, x1, y1 = shapely.total_bounds([i["geom"] for i in after or pool])
        gx, gy = np.meshgrid(np.linspace(x0, x1, 60), np.linspace(y0, y1, 60))
        count = lambda items: sum((shapely.contains_xy(i["geom"], gx, gy) * (1 - i["cloud"] / 100) for i in items), np.zeros(gx.shape))
        a, b = count(after), count(before)
        score = np.sqrt(a * b) if before and after and (a * b).any() else a + b
        for _ in range(3):
            if score.max() <= 0:
                break
            r, c = np.unravel_index(score.argmax(), score.shape)
            places.append((float(gx[r, c]), float(gy[r, c])))
            score[max(0, r - 8) : r + 9, max(0, c - 8) : c + 9] = 0
        best, least = None, 9.0
        for p in places:
            over = [i for i in pool if i["geom"].contains(shapely.Point(p))]
            sides = {i["before"] for i in over}
            if not over or (before and after and len(sides) < 2):
                continue
            # On the interactive map avoid dozens of additional remote imagery reads.
            cloud = {i["key"]: i["cloud"] / 100 for i in over} if fast else self.local_cloud(over, p)
            worst = max(min(cloud[i["key"]] for i in over if i["before"] == k) for k in sides)
            if worst < least:
                best, least = p, worst
            if worst <= 0.15:
                break
        if best is None:
            p = min(pool, key=lambda i: i["cloud"])["geom"].representative_point()
            best = (p.x, p.y)
        return best

    def local_cloud(self, items, at, km=1.2):
        """Share of white or empty pixels around a place, from a tiny version of each image: {key: 0 to 1}."""
        lon, lat = at
        dy, dx = km / 2 / 110.6, km / 2 / (111.3 * np.cos(np.radians(lat)))
        t, w, h, _ = view_grid((lat - dy, lon - dx, lat + dy, lon + dx), 96, 96)

        def one(i):
            known = i.setdefault("local", {})
            spot = (round(lon, 3), round(lat, 3))
            if spot not in known:
                try:
                    rgb, mask = _part(i["url"], "EPSG:3857", t, w, h)
                    low, high = rgb.min(axis=0).astype(int), rgb.max(axis=0).astype(int)
                    known[spot] = float((~mask | ((low > 165) & (high - low < 40))).mean())
                except rasterio.errors.RasterioError:
                    known[spot] = 1.0
            return known[spot]

        with ThreadPoolExecutor(8) as pool:
            return dict(zip([i["key"] for i in items], pool.map(one, items)))

    def scenes(self, event, bounds, country=None, *, start=None, end=None):
        """The images that touch a view (south, west, north, east), oldest first. One scene can have many files."""
        s, w, n, e = bounds
        view, centre = shapely.box(w, s, e, n), shapely.Point((w + e) / 2, (s + n) / 2)
        inside = self.boundary(country)
        if inside is not None:
            if not inside.covers(centre):
                return []
            if not inside.covers(view):
                view = view.intersection(inside)
        found = {}
        first, last = _limits(start, end)
        for i in self._query(event, view):
            if not first <= i["date"] <= last:
                continue
            x = found.setdefault(
                i["key"], dict(key=i["key"], date=i["date"], before=i["before"],
                               gsd=i["gsd"], items=[], centre=False, cloud=0)
            )
            x["items"].append(i)
            if i["geom"].covers(centre):
                here = i.get("local", {}).get((round(centre.x, 3), round(centre.y, 3)))
                x["centre"], x["cloud"] = True, i["cloud"] if here is None else here * 100
                x["gsd"] = i["gsd"]
        for x in found.values():
            if not x["centre"]:
                x["cloud"] = float(np.mean([i["cloud"] for i in x["items"]]))
        return sorted(found.values(), key=lambda x: (x["date"], x["key"]))


def choose(scenes):
    """The last clear scene before the event and the first clear scene after it -> (left, right)."""
    seen = sorted((s for s in scenes if s["centre"]), key=lambda s: s["date"])
    before, after = [s for s in seen if s["before"]], [s for s in seen if not s["before"]]

    def first_clear(side):
        day = next((s["date"] for s in side if s["cloud"] <= 15), None)
        candidates = [s for s in side if s["date"] == day] if day else side
        return min(candidates, key=lambda s: (s["cloud"], s["gsd"], s["key"]))

    if before and after:
        return first_clear(before[::-1]), first_clear(after)
    if len({s["date"] for s in seen}) > 1:
        old = first_clear(seen)
        new = [s for s in seen[::-1] if s["date"] != old["date"]]
        return tuple(sorted((old, first_clear(new)), key=lambda s: s["date"]))
    return (first_clear(seen), None) if seen else (None, None)


# ---------------- pixels ----------------
def view_grid(bounds, width, height):
    """A web map grid for (south, west, north, east) -> (transform, width, height, map bounds)."""
    from rasterio.warp import transform_bounds

    s, w, n, e = bounds
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", "EPSG:3857", w, s, e, n)
    t = Affine((x1 - x0) / width, 0, x0, 0, -(y1 - y0) / height, y1)
    return t, width, height, ((s, w), (n, e))


def _open(url):
    """Use the notebook's verified Python transport if GDAL lacks its CA bundle."""
    try:
        return rasterio.open(url)
    except rasterio.errors.RasterioIOError as exc:
        if not str(url).startswith("https://") or "certificate" not in str(exc).lower():
            raise
        import aiohttp
        import fsspec

        fs = fsspec.filesystem(
            "http", client_kwargs={"trust_env": True, "timeout": aiohttp.ClientTimeout(total=25, connect=6)},
            block_size=524288,
            cache_type="blockcache", cache_options={"maxblocks": 16},
        )
        return rasterio.open(url, opener=fs)


def _part(url, crs, t, width, height):
    """One image file on the wanted grid -> (rgb, mask). GDAL downloads only the needed blocks and zoom level."""
    with rasterio.Env(**GDAL), _open(url) as src:
        return _warp(src, crs, t, width, height)


def _warp(src, crs, t, width, height):
    from rasterio.enums import ColorInterp, Resampling
    from rasterio.vrt import WarpedVRT

    own = src.nodata is not None or ColorInterp.alpha in src.colorinterp
    with WarpedVRT(
        src, crs=crs, transform=t, width=width, height=height, resampling=Resampling.bilinear, add_alpha=not own
    ) as v:
        bands = (1, 2, 3) if src.count >= 3 else (1, 1, 1)
        rgb, mask = v.read(bands), v.dataset_mask() > 0
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype("uint8")
    return rgb, mask & rgb.any(axis=0)


def overview(url, bounds):
    """Fast, display-only first paint from a tiled Maxar TIFF. A missing overview is harmless."""
    import requests

    if not url.startswith(("https://maxar-opendata.s3.amazonaws.com/events/",
                           "https://vantor-opendata.s3.amazonaws.com/events/")):
        return None
    # In a COG the small pyramid levels come first. Bound both the transfer and memory
    # even if an upstream server ignores Range. Never substitute this for a native read.
    # Maxar's compact tile pyramids fit a coarser first look into half a MiB.
    maxar = url.startswith("https://maxar-opendata.")
    size, level = (512 * 1024, 3) if maxar else (1536 * 1024, 2)
    with requests.get(url, headers={"Range": f"bytes=0-{size-1}"}, timeout=10, stream=True) as response:
        if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith("bytes 0-"):
            return None
        head = response.raw.read(size)
    t, w, h, _ = view_grid(bounds, 400, 230)
    with rasterio.Env(**GDAL), rasterio.io.MemoryFile(head) as data, data.open(overview_level=level) as src:
        rgb, mask = _warp(src, "EPSG:3857", t, w, h)
    if not mask.all():
        return None
    return picture(np.concatenate((rgb, (mask * 255).astype("uint8")[None])))


def read(items, crs, t, width, height, boundary=None):
    """Join the image files of one scene on one grid -> uint8 (4, height, width): red, green, blue, alpha."""
    if len(items) > MAX_TILES:
        raise ValueError("Zoom in a little to see the images.")
    out = np.zeros((4, height, width), "uint8")
    errors = 0

    def job(i):
        try:
            return _part(i["url"], crs, t, width, height)
        except (rasterio.errors.RasterioError, OSError):
            return None

    # Limit peak memory on CPU laptops. A single file needs no extra worker.
    def merge(got):
        nonlocal errors
        if got is None:
            errors += 1
            return
        rgb, mask = got
        new = mask & (out[3] == 0)
        np.copyto(out[:3], rgb, where=new)
        out[3, new] = 255

    if len(items) == 1:
        merge(job(items[0]))
    else:
        limit = min(4, max(1, 12_000_000 // (width * height)))
        with ThreadPoolExecutor(limit) as pool:
            for start in range(0, len(items), limit):
                for got in pool.map(job, items[start:start + limit]):
                    merge(got)
    if errors == len(items):
        raise ValueError("The image did not open. Please check the internet and try again.")
    if errors:
        raise ValueError("Part of this scene did not open. Retry or zoom in to a smaller view.")
    if boundary is not None:
        from rasterio.features import geometry_mask
        from rasterio.transform import array_bounds
        from rasterio.warp import transform_bounds, transform_geom

        extent = shapely.box(*transform_bounds(crs, "EPSG:4326", *array_bounds(height, width, t)))
        if not boundary.covers(extent):
            cut = boundary.intersection(extent)
            if cut.is_empty:
                raise ValueError("No pixels in the selected country.")
            polygon = transform_geom("EPSG:4326", crs, cut.__geo_interface__)
            out[:, geometry_mask([polygon], (height, width), t)] = 0
    if not out[3].any():
        raise ValueError("No valid pixels here. Move back to the event or choose another date.")
    return out


def picture(rgba):
    """An image as an address that the map can show."""
    import base64
    import io
    from PIL import Image

    f = io.BytesIO()
    Image.fromarray(rgba.transpose(1, 2, 0)).save(f, "WEBP", quality=86, method=2)
    return "data:image/webp;base64," + base64.b64encode(f.getvalue()).decode()


def save_view(scene, bounds, path, tags=None, max_px=6000, boundary=None):
    """Save one scene inside (south, west, north, east) as a GeoTIFF in metres (UTM). Returns the pixel size."""
    from rasterio.warp import transform_bounds

    s, w, n, e = bounds
    zone = int(np.clip((w + e) / 2 // 6 + 31, 1, 60))
    crs = rasterio.crs.CRS.from_epsg((32600 if (s + n) / 2 >= 0 else 32700) + zone)
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", crs, w, s, e, n)
    px = max(scene["gsd"], np.ceil(max(x1 - x0, y1 - y0) * 100 / max_px) / 100)
    width, height = int(np.ceil((x1 - x0) / px)), int(np.ceil((y1 - y0) / px))
    t = Affine(px, 0, x0, 0, -px, y1)
    a = read(scene["items"], crs, t, width, height, boundary)
    with rasterio.open(
        path, "w", driver="GTiff", width=width, height=height, count=3, dtype="uint8", crs=crs, transform=t,
        photometric="RGB", compress="deflate", predictor=2, tiled=True, nodata=0, bigtiff="if_safer",
    ) as f:  # fmt: skip
        f.write(a[:3])
        f.write_mask(a[3])
        f.descriptions = ("red", "green", "blue")
        f.update_tags(LICENSE="CC BY-NC 4.0", CREDIT="Maxar / Vantor Open Data Program", DATE=scene["date"], SCENE=scene["key"], **(tags or {}))
    return px


_catalog = None


def catalog():
    global _catalog
    if _catalog is None:
        _catalog = Catalog()
    return _catalog


def find_events(text="", hazard=None, *, start=None, end=None, source="All", live=False):
    """List events with image time spans overlapping inclusive start/end dates.

    An event can have gaps in its coverage. The map filters individual acquisitions.
    Local by default. Use live=True to discover additional Vantor collections.
    """
    import pandas as pd

    c = catalog()
    date_range(start, end)
    if live and str(source).lower() != "maxar":
        c.refresh()
    table = pd.DataFrame(
        [
            dict(date=e.date, event=e.title, hazard=e.hazard, countries=", ".join(e.countries), images=e.images,
                 first_image=e.first, last_image=e.last, source=e.source, id=e.id)
            for e in c.search(text, hazard, start=start, end=end, source=source)
        ],
        columns="date event hazard countries images first_image last_image source id".split(),
    )  # fmt: skip

    table.attrs["catalog_note"] = c.note
    return table


async def find_events_async(*args, **kwargs):
    """Await a live catalogue query without blocking other notebook widgets."""
    kwargs.setdefault("live", True)
    from .jobs import background
    return await background(lambda: find_events(*args, **kwargs), timeout=60)

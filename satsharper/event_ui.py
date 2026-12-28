"""The disaster panel on the map: search a country, open an event, compare before and after."""

import asyncio
import os
import re
import time
import zipfile
from contextlib import contextmanager
from html import escape
from pathlib import Path
from tempfile import mkdtemp

import ipyleaflet as L
import ipywidgets as W
import numpy as np

from . import events as E
from .sources import search_place

SLIDER, BEFORE, AFTER = "Slider", "Before", "After"
LEFT, RIGHT = "#2F7BD9", "#E8590C"
MIN_ZOOM = 14
SIZE = (1500, 860)  # pixels of the first picture; later pictures follow the real map size


class EventPanel:
    """Used through the map: m.events.search("nepal"), m.events.open("Libya-Floods-Sept-2023")"""

    def __init__(self, host, button, icon):
        self.host, self.catalog = host, E.catalog()
        self.button = icon("events", "Disaster images: before and after")
        self.event, self.found, self.scenes, self.pair = None, [], [], (None, None)
        self._images, self._view, self._cache = {}, None, {}
        self._split, self._lines, self._pins = None, None, None
        self._timer, self._busy, self._country = None, False, None
        full = W.Layout(width="100%")
        name = {"description_width": "52px"}
        self.text = W.Text(
            placeholder="Nepal, flood, Derna…",
            continuous_update=False,
            layout=W.Layout(flex="1 1 auto", width="auto", min_width="0px"),
        )
        self.go = button("Find", "ss-blue", "", "54px", "Find disaster images")
        self.hazard = W.Dropdown(
            options=["All", *[h for h in E.HAZARDS if h != "Other"]], value="All", description="Hazard", style=name, layout=full
        )
        self.list = W.Select(options=[], rows=7, layout=W.Layout(width="100%", height="142px"))
        self.newer = button("Newer", "ss-plain", "chevron-left", "32%")
        self.older = button("Older", "ss-plain", "chevron-right", "32%")
        self.all = button("Show all", "ss-plain", "", "32%", "Show every event of this list on the map")
        self.about = W.HTML(layout=full)
        self.left = W.Dropdown(options=[], description="Left", style=name, layout=full)
        self.right = W.Dropdown(options=[], description="Right", style=name, layout=full)
        self.pick_box = W.VBox([self.left, self.right], layout=W.Layout(display="none"))
        self.msg = W.HTML()
        row = lambda *w: W.HBox(w, layout=W.Layout(align_items="center", justify_content="space-between"))
        self.box = W.VBox(
            [
                W.HTML('<div class="ss-title">Disaster images</div>'),
                row(self.text, self.go),
                self.hazard,
                self.list,
                row(self.newer, self.older, self.all),
                self.about,
                self.pick_box,
                self.msg,
                W.HTML(
                    '<div class="ss-note">Free images of about 0.3 to 1 m, only for big disasters. '
                    "© Maxar / Vantor, CC BY-NC 4.0: not for commercial use.</div>"
                ),
            ],
            layout=W.Layout(width="292px", max_width="76vw", display="none", max_height="535px", overflow="hidden auto"),
        )
        self.box.add_class("satsharper").add_class("ss-popover")

        # the bar at the bottom of the map
        self.title = W.HTML()
        self.mode = W.ToggleButtons(options=[SLIDER, BEFORE, AFTER], style={"button_width": "62px"})
        self.save = button("Download", "ss-blue", "download", "100px", "Save this view as GeoTIFF files")
        self.quit = button("Close", "ss-plain", "", "62px", "Close the disaster images")
        self.bar = W.VBox(
            [self.title, W.HBox([self.mode, self.save, self.quit], layout=W.Layout(align_items="center", flex_flow="row wrap"))],
            layout=W.Layout(padding="6px 8px", display="none", max_width="min(86vw,440px)"),
        )
        self.bar.add_class("satsharper").add_class("ss-compare")
        self.css = W.HTML(layout=W.Layout(height="0px", margin="0", overflow="hidden"))
        host.map.add(L.WidgetControl(widget=self.bar, position="bottomleft", transparent_bg=True))

        self.go.on_click(self._safe(lambda: self._typed()))
        self.text.observe(self._safe(lambda: self.text.value.strip() and self._typed()), "value")
        self.hazard.observe(self._safe(lambda: self._typed()), "value")
        self.list.observe(self._safe(self._picked), "value")
        self.newer.on_click(self._safe(lambda: self._step(-1)))
        self.older.on_click(self._safe(lambda: self._step(1)))
        self.all.on_click(self._safe(self.overview))
        self.left.observe(self._safe(self._sides), "value")
        self.right.observe(self._safe(self._sides), "value")
        self.mode.observe(lambda c: c["new"] and self.event and not self._busy and self._show(c["new"]), "value")
        self.save.on_click(self._safe(self.download))
        self.quit.on_click(lambda _: self.close())
        host.map.observe(self._moved, "bounds")

    # ---------------- small helpers ----------------
    def _say(self, text, color="#1F2933"):
        self.msg.value = f"<div style='color:{color};line-height:1.45;padding:4px 2px'>{text}</div>" if text else ""

    def _safe(self, work):
        def f(_=None):
            if self._busy:
                return
            self._busy = True
            try:
                work()
            except Exception as e:
                text = str(e) if isinstance(e, ValueError) else f"{type(e).__name__} · {str(e)[:200]}"
                self._say(escape(text), "#C92A2A")
                self.host._pane("events")
            finally:
                self._busy = False

        return f

    @contextmanager
    def _hold(self):
        """Lists and buttons do not react while the code itself changes them."""
        was, self._busy = self._busy, True
        try:
            yield
        finally:
            self._busy = was

    def show_panel(self):
        """Open the panel. The list of events opens with it."""
        self.host._pane("events")
        if not self.found:
            self._safe(lambda: self.search("", go=False))()

    # ---------------- search ----------------
    def _typed(self):
        self.search(self.text.value, self.hazard.value)

    def search(self, text="", hazard="All", go=True):
        """Find events for a country, a place or a hazard, newest first. The newest one opens on the map."""
        with self._hold():
            return self._search(text.strip(), hazard, go)

    def _search(self, text, hazard, go):
        self._say("Searching…", "#5F6B7A")
        self.catalog.refresh()
        self._country, at = self.catalog.named(text), None
        found = self.catalog.search(text, hazard)
        if text and not found:
            try:
                name, la, lo, box = search_place(text, 1)[0]
                found = [e for e in self.catalog.near(la, lo, box) if hazard in ("All", None) or e.hazard == hazard]
                at = (lo, la)
            except ValueError:
                pass
        if not found:
            self._set_list([])
            raise ValueError(
                f"No free disaster images were found for “{text or hazard}”. Maxar and Vantor give free images only for big disasters."
            )
        self._set_list(found)
        what = f"for {text}" if text else "in the world"
        self._say(f"<b>{len(found)}</b> event{'s' * (len(found) > 1)} {escape(what)}, newest first. {self.catalog.note}", "#007465")
        if not text and hazard == "All":
            go = False
        if go:
            self.open(found[0], at)
        else:
            self.overview()
        return found

    def _set_list(self, found):
        main = self._country
        label = lambda e: f"{e.start:%Y-%m} · {e.title}" + (
            f" ({next(iter(e.countries))})" if main and e.countries.get(main, 1) < 0.3 and e.countries else ""
        )
        self.list.options = [(label(e), e.id) for e in found]
        self.list.value = None
        self.found = found

    def _picked(self):
        e = next((e for e in self.found if e.id == self.list.value), None)
        if e and e is not self.event:
            self.open(e)

    def _step(self, n):
        if not self.found:
            return self.search("", go=False)
        k = self.found.index(self.event) + n if self.event in self.found else 0
        if not 0 <= k < len(self.found):
            raise ValueError("This is the newest event of the list." if n < 0 else "This is the oldest event of the list.")
        self.open(self.found[k])

    def overview(self):
        """Show every event of the list as a point on the map."""
        self._drop_images()
        self._clear_pins()
        if not self.found:
            return
        pins, places = [], []
        for e in self.found:
            shape = e.area
            country = self.catalog.country(self._country) if self._country else None
            if country is not None and country.intersects(shape):
                shape = country.intersection(shape)
            p = shape.representative_point()
            places.append((p.y, p.x))
            pin = L.CircleMarker(location=(p.y, p.x), radius=8, color="#fff", weight=2, fill_color=RIGHT, fill_opacity=0.95, title=e.title)
            pin.popup = W.HTML(f"<b>{escape(e.title)}</b><br>{e.when} · {e.images} images")
            pin.on_click(self._safe(lambda e=e: self.open(e)))
            pins.append(pin)
        self._pins = L.LayerGroup(layers=tuple(pins))
        self.host.map.add(self._pins)
        a = np.array(places)
        s, w, n, e = a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()
        if max(n - s, e - w) > 100:
            self.host.map.center, self.host.map.zoom = (15, 10), 2
        else:
            self.host.look_at(s - 0.6, w - 0.6, n + 0.6, e + 0.6)
        self.host._resume()

    def _clear_pins(self):
        if self._pins is not None:
            self._pause()
            self.host._no_slider()
            self.host.map.remove(self._pins)
            self._pins = None

    # ---------------- open one event ----------------
    def open(self, event, at=None):
        """Open an event (its id also works): the best place, the last image before and the first image after."""
        if isinstance(event, str):
            self.catalog.refresh()
            known = {e.id: e for e in self.catalog.events}
            if event not in known:
                raise ValueError(f"There is no event with the name {event}. See satsharper.find_events()")
            event = known[event]
        with self._hold():
            return self._open(event, at)

    def _open(self, event, at):
        self._drop_images()
        self._clear_pins()
        self.host._pane("events")
        self._say(f"Opening {escape(event.title)}…", "#5F6B7A")
        lon, lat = self.catalog.spot(event, at, self._country)
        self.event = event
        if event in self.found:
            self.list.value = event.id
        about = escape(re.sub(r"\s+", " ", event.about))
        about = about[:260].rsplit(" ", 1)[0] + "…" if len(about) > 260 else about
        self.about.value = (
            f'<div class="ss-stat"><b>{escape(event.title)}</b><br>{event.when} · {escape(", ".join(event.countries) or "Sea")}<br>'
            f"{event.images:,} image files, {event.first} to {event.last}</div>" + (f'<div class="ss-note">{about}</div>' if about else "")
        )
        if self.host.view.value != "Hide" and self.host._now:
            self.host.view.value = "Hide"
        self.host.compare_box.layout.display = "none"
        if not self.host._base_selected:
            self.host.basemap.value = "Satellite"
        self.host.map.center, self.host.map.zoom = (lat, lon), 16
        self.load(self._around(lat, lon, 16, *SIZE), SIZE, new=True)
        return event

    @staticmethod
    def _around(lat, lon, zoom, width, height):
        """The view (south, west, north, east) of a map with this centre, zoom and size."""
        deg = 360 / 256 / 2**zoom
        dy = deg * np.cos(np.radians(lat))
        return lat - dy * height / 2, lon - deg * width / 2, lat + dy * height / 2, lon + deg * width / 2

    def _choices(self, keep):
        """Fill the two date lists with the scenes of this view."""
        side = lambda s: "Before" if s["before"] else "After"
        options = [(f"{side(s)} {s['date']} · {s['cloud']:.0f}% cloud", s["key"]) for s in self.scenes]
        keys = {s["key"]: s for s in self.scenes}
        left, right = (keys.get(k) for k in keep)
        if not (left and right and (left["centre"] or right["centre"])):
            left, right = E.choose(self.scenes)
        self.left.options = self.right.options = options
        self.left.value = left["key"] if left else None
        self.right.value = right["key"] if right else None
        self.pair = (left, right)
        self.pick_box.layout.display = "" if options else "none"

    def _sides(self):
        """The person chose another date."""
        if not self.event or None in (self.left.value, self._view):
            return
        keys = {s["key"]: s for s in self.scenes}
        self.pair = (keys.get(self.left.value), keys.get(self.right.value))
        self._draw()

    def load(self, bounds, size, new=False):
        """Read the images of a view and put them on the map."""
        with self._hold():
            self._load(bounds, size, new)

    def _load(self, bounds, size, new):
        keep = (None, None) if new else tuple(s and s["key"] for s in self.pair)
        self.scenes = self.catalog.scenes(self.event, bounds)
        self._view = (bounds, size)
        if not self.scenes:
            self._say("There is no image here. The coloured lines show where the images are.", "#B35900")
            return
        self._choices(keep)
        self._draw()

    def _draw(self):
        start = time.monotonic()
        bounds, size = self._view
        self._say("Loading the real image…", "#5F6B7A")
        t, width, height, box = E.view_grid(bounds, *size)
        pictures = []
        for s in self.pair:
            if s is None:
                pictures.append(None)
                continue
            key = (s["key"], bounds, size)
            if key not in self._cache:
                self._cache[key] = E.picture(E.read(s["items"], "EPSG:3857", t, width, height))
                while len(self._cache) > 8:
                    self._cache.pop(next(iter(self._cache)))
            pictures.append(self._cache[key])
        both = all(pictures)
        fresh = bool(self._images) != any(pictures) or both != (len(self._images) == 2)
        if fresh:
            self._drop_layers()
        for side, address, pane in ((BEFORE, pictures[0], "ss_low"), (AFTER, pictures[1], "ss_high")):
            if address is None:
                continue
            if side in self._images:  # the picture changes at its place, so the slider does not jump
                with self._images[side].hold_sync():
                    self._images[side].url, self._images[side].bounds = address, box
            else:
                self._images[side] = L.ImageOverlay(url=address, bounds=box, pane=pane, name=side, opacity=self.host.opacity.value)
        if fresh:
            self.mode.options = [SLIDER, BEFORE, AFTER] if both else [BEFORE]
            self.mode.value = SLIDER if both else BEFORE
            self.mode.layout.display = "" if both else "none"
            self._show(self.mode.value)
        self._text(both)
        self.bar.layout.display = ""
        self._footprints()
        self._say(f"&#10004; Loaded in {time.monotonic() - start:.0f} s. Drag the map, and the images follow.", "#007465")

    def _text(self, both):
        left, right = self.pair
        e = self.event
        one = left or right
        tag = lambda s: f"{s['date']} · {s['gsd']:.1f} m"
        if both:
            text = f"<b>{escape(e.title)}</b> · {e.when}<br>&#9664; {tag(left)} &nbsp;|&nbsp; {tag(right)} &#9654;"
            if left["before"] == right["before"]:
                text += f"<br><small>Both images are from {'before' if left['before'] else 'after'} the event.</small>"
        else:
            text = f"<b>{escape(e.title)}</b> · {e.when}<br>Only one image here: {tag(one)}, {'before' if one['before'] else 'after'} the event"
        self.title.value = text + f"<br><small>{E.LICENSE}</small>"
        word = lambda s, w: w if s and s["before"] == (w == "Before") else ("Earlier" if w == "Before" else "Later")
        if both:
            self.css.value = (
                "<style>"
                f'.satsharper-map .leaflet-sbs-divider::before{{content:"{word(left, "Before")}  ·  {left["date"]}" !important}}'
                f'.satsharper-map .leaflet-sbs-divider::after{{content:"{word(right, "After")}  ·  {right["date"]}" !important}}'
                "</style>"
            )

    def _footprints(self):
        """Outlines of the two chosen scenes: blue for left, orange for right."""
        import json
        import shapely

        shapes = []
        for s, color in zip(self.pair, (LEFT, RIGHT)):
            if s:
                every = [i["geom"] for i in self.catalog.items(self.event) if i["key"] == s["key"]]
                g = shapely.simplify(shapely.union_all(every, grid_size=1e-5), 1e-4)
                shapes.append({"type": "Feature", "properties": {"style": {"color": color}}, "geometry": json.loads(shapely.to_geojson(g))})
        key = tuple(s and s["key"] for s in self.pair)
        if self._lines is not None and self._lines[0] == key:
            return
        layer = L.GeoJSON(
            data={"type": "FeatureCollection", "features": shapes},
            style={"fillOpacity": 0, "weight": 2},
            name="Image outlines",
        )
        self._pause()
        self.host._no_slider()
        if self._lines is not None:
            self.host.map.remove(self._lines[1])
        self.host.map.add(layer)
        self._lines = (key, layer)
        self.resume()

    # ---------------- layers ----------------
    def _show(self, what):
        self._pause()
        self.host._no_slider()
        for side, layer in self._images.items():
            want = what == side or (what != SLIDER and len(self._images) == 1)
            if want and layer not in self.host.map.layers:
                self.host.map.add(layer)
            elif not want and layer in self.host.map.layers:
                self.host.map.remove(layer)
        self.resume()

    def _pause(self):
        """The slider must not be open while the layers of the map change."""
        if self._split is not None:
            self.host.map.remove(self._split)
            self._split = None

    def resume(self):
        if self.event and self.mode.value == SLIDER and len(self._images) == 2 and self._split is None and self.host._split is None:
            self._split = L.SplitMapControl(left_layer=self._images[BEFORE], right_layer=self._images[AFTER])
            self.host.map.add(self._split)

    def opacity(self, value):
        for layer in self._images.values():
            layer.opacity = value

    def _drop_layers(self):
        self._pause()
        for layer in self._images.values():
            if layer in self.host.map.layers:
                self.host.map.remove(layer)
        self._images = {}

    def _drop_images(self):
        if self._timer:
            self._timer.cancel()
        self._drop_layers()
        if self._lines is not None:
            self.host.map.remove(self._lines[1])
            self._lines = None
        self.event, self._view, self.scenes, self.pair = None, None, [], (None, None)
        self.bar.layout.display = self.pick_box.layout.display = "none"
        self.about.value = self.css.value = ""

    def close(self):
        """Remove the disaster images. Your Sentinel-2 work stays."""
        self._drop_images()
        self._clear_pins()
        self._say("")
        self.list.value = None
        if self.host._now and self.bar.layout.display == "none":
            self.host.compare_box.layout.display = ""
            self.host.compare("Slider" if "Slider" in self.host.view.options else "10 m")

    # ---------------- the images follow the map ----------------
    def _moved(self, change):
        """Wait until the map stands still, then load the new view."""
        if not self.event or not self._view:
            return
        if self._timer:
            self._timer.cancel()
        try:
            self._timer = asyncio.get_running_loop().call_later(0.6, self._safe(self.follow))
        except RuntimeError:  # no running notebook
            self._timer = None

    def follow(self):
        """Load the images again when the map shows a part that is not loaded, or a closer zoom."""
        b, zoom = self.host.map.bounds, self.host.map.zoom
        if not self.event or not self._view or len(b) != 2:
            return
        (s, w), (n, e) = b
        (s0, w0, n0, e0), (width, _) = self._view
        deg = 360 / 256 / 2**zoom
        inside = s >= s0 and w >= w0 and n <= n0 and e <= e0
        fine = (e0 - w0) / width <= deg * 1.05 or (e0 - w0) / width * 111000 * np.cos(np.radians(s)) <= 0.35
        if inside and fine:
            return
        if zoom < MIN_ZOOM:
            self._say("Zoom in to load the images of a new place.", "#5F6B7A")
            return
        px = lambda span: int(np.clip(span / deg, 300, 2600))
        wide, high = px(e - w), px((n - s) / np.cos(np.radians((n + s) / 2)))
        size = int(wide * 1.25), int(high * 1.25)
        self.load(self._around((n + s) / 2, (w + e) / 2, zoom, *size), size)

    # ---------------- download ----------------
    def download(self):
        """Save this view as GeoTIFF files in metres, with a small text about the source. Returns the zip."""
        if not self.event or not self._view:
            raise ValueError("First open an event.")
        b = self.host.map.bounds
        bounds = (*b[0], *b[1]) if len(b) == 2 and self.host.map.zoom >= MIN_ZOOM else self._view[0]
        folder = Path(self.host.folder)
        folder.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", self.event.id)
        d = Path(mkdtemp(prefix=safe + "_", dir=folder))
        text = [f"{self.event.title} ({self.event.when})", f"Event id: {self.event.id}", ""]
        names = ("left", "right")
        for name, s in zip(names, self.pair):
            if s is None:
                continue
            self._say(f"Downloading the {s['date']} image in full detail…", "#5F6B7A")
            here = {**s, "items": [i for i in s["items"] if i["geom"].intersects(self._shape(bounds))]}
            side = "before" if s["before"] else "after"
            path = d / f"{side}_{s['date']}_{name}.tif"
            px = E.save_view(here, bounds, path, {"EVENT": self.event.id})
            text += [f"{path.name}: {side} the event, scene {s['key']}, pixel {px} m", *[f"  {i['url']}" for i in here["items"]]]
        text += ["", E.LICENSE, "https://creativecommons.org/licenses/by-nc/4.0/", "RGB pictures for looking and mapping. The values are not reflectance."]
        (d / "source.txt").write_text("\n".join(text), encoding="utf-8")
        z = d.with_suffix(".zip")
        with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as f:
            for path in sorted(d.iterdir()):
                f.write(path, path.name)
        self._say(f"&#10004; Saved: {escape(str(z))}", "#007465")
        try:
            from google.colab import files

            files.download(os.fspath(z))
        except ImportError:
            self.host._pane("events")
        return str(z)

    @staticmethod
    def _shape(bounds):
        import shapely

        return shapely.box(bounds[1], bounds[0], bounds[3], bounds[2])

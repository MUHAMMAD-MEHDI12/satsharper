"""The disaster panel on the map: search a country, open an event, compare before and after."""

import asyncio
import os
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from html import escape
from pathlib import Path
from tempfile import mkdtemp

import ipyleaflet as L
import ipywidgets as W
import numpy as np
import shapely
from rasterio.errors import RasterioError

from . import events as E
from .sources import search_place

SLIDER, BEFORE, AFTER = "Slider", "Before", "After"
LEFT, RIGHT = "#2F7BD9", "#E8590C"
MIN_ZOOM = 14
ZOOM = 17  # houses and roads are clear
SIZE = (1500, 860)  # map pixels of the first picture; later pictures follow the real map size


class EventPanel:
    """Used through the map: m.events.search("nepal"), m.events.open("Libya-Floods-Sept-2023")"""

    def __init__(self, host, button, icon):
        self.host, self.catalog = host, E.catalog()
        self.button = icon("events", "Disaster images: before and after")
        self.event, self.found, self.scenes, self.pair = None, [], [], (None, None)
        self._images, self._view, self._cache = {}, None, {}
        self._lines, self._pins, self._labels = None, None, (BEFORE, AFTER)
        self._timer, self._busy, self._country = None, False, None
        self._pending = self._refresh = self._drawing = None
        self._at = self._origin = self._base_opacity = None
        self._searched = False
        self._shown = None
        full = W.Layout(width="100%")
        name = {"description_width": "52px"}
        self.text = W.Text(
            placeholder="Pakistan, flood, Derna…",
            continuous_update=False,
            layout=W.Layout(flex="1 1 auto", width="auto", min_width="0px"),
        )
        self.go = button("Find", "ss-blue", "", "54px", "Find disaster images")
        self.hazard = W.Dropdown(
            options=["All", *E.HAZARDS], value="All", description="Hazard", style=name, layout=full
        )
        self.list = W.Select(options=[], rows=5, layout=W.Layout(width="100%", height="104px"))
        self.clear = button("Clear", "ss-plain", "", "48px", "Clear country and hazard")
        self.collapse = button("−", "ss-plain", "", "30px", "Collapse disaster search")
        self.home = button("Recenter", "ss-plain", "", "82px", "Return to the opening view")
        self.site = W.Dropdown(options=[], layout=W.Layout(flex="1", width="auto", min_width="0"))
        self.location = W.HBox([self.site, self.home], layout=W.Layout(display="none", align_items="center"))
        self.newer = button("Newer", "ss-plain", "chevron-left", "32%")
        self.older = button("Older", "ss-plain", "chevron-right", "32%")
        self.all = button("Show all", "ss-plain", "", "32%", "Show every event of this list on the map")
        self.about = W.HTML(layout=full)
        self.left = W.Dropdown(options=[], description="Left", style=name, layout=W.Layout(width="100%"))
        self.right = W.Dropdown(options=[], description="Right", style=name, layout=W.Layout(width="100%"))
        self.pick_box = W.VBox([self.left, self.right], layout=W.Layout(display="none"))
        self.msg = W.HTML()
        row = lambda *w: W.HBox(w, layout=W.Layout(align_items="center", justify_content="space-between"))
        head = row(W.HTML('<div class="ss-title">Disaster images</div>', layout=W.Layout(flex="1")), self.clear, self.collapse)
        head.add_class("ss-sticky")
        self.box = W.VBox(
            [
                head,
                row(self.text, self.go),
                self.hazard,
                self.list,
                row(self.newer, self.older, self.all),
                self.location,
                self.pick_box,
                self.msg,
                self.about,
                W.HTML('<div class="ss-note">© Maxar / Vantor · CC BY-NC 4.0</div>'),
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
        host.map.add(L.WidgetControl(widget=self.bar, position="bottomleft", transparent_bg=True))

        self.go.on_click(self._safe(self._typed))
        self.text.observe(self._queue, "value")
        self.hazard.observe(self._queue, "value")
        self.collapse.on_click(lambda _: self.host._pane(None))
        self.clear.on_click(self._safe(lambda: self.search("", go=False)))
        self.home.on_click(self._safe(self._recenter))
        self.site.observe(self._safe(self._recenter), "value")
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
        if not self._searched and self.event is None:
            self._safe(lambda: self.search("", go=False))()

    # ---------------- search ----------------
    def _queue(self, change):
        # Enter, blur, Find and the hazard selection can arrive in the same notebook turn.
        if self._busy:
            return
        if self._pending:
            self._pending.cancel()
        try:
            self._pending = asyncio.get_running_loop().call_later(0.22, self._safe(self._typed))
        except RuntimeError:
            self._safe(self._typed)()

    def _typed(self):
        self.search(self.text.value, self.hazard.value)

    def _update_catalog(self):
        """Show the local archive immediately in a notebook. Merge live results without moving the map."""
        if self.catalog._live or self._refresh:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.catalog.refresh()
            return

        async def refresh():
            try:
                await asyncio.to_thread(self.catalog.refresh)
                if not self._searched or self._at or self._pending:
                    return
                hits = self.catalog.search(self.text.value, self.hazard.value)
                if not hits and not self.found:
                    self._say("No free disaster images match these filters. " + self.catalog.note, "#B35900")
                if hits and hits != self.found:
                    with self._hold():
                        self._set_list(hits)
                        if self.event in hits:
                            self.list.value = self.event.id
                            self._navigation()
                        elif not self.event:
                            self._say(f"{len(hits)} matching events. Select one to open it.")
                            if self._pins is not None:
                                self.overview()
            finally:
                self._refresh = None

        self._refresh = loop.create_task(refresh())

    def search(self, text="", hazard="All", go=True):
        """Find events for a country, a place or a hazard, newest first."""
        if self._pending:
            self._pending.cancel()
            self._pending = None
        text, hazard = text.strip(), (hazard or "All").strip().title()
        with self._hold():
            self.text.value, self.hazard.value = text, hazard
            return self._search(text, hazard, go)

    def _search(self, text, hazard, go):
        self._say("Searching…", "#5F6B7A")
        self._searched = True
        self._country, self._at = self.catalog.named(text), None
        self._update_catalog()
        found = self.catalog.search(text, hazard)
        if text and not found and not self._country:
            try:
                _, la, lo, box = search_place(text, 1)[0]
                found = [e for e in self.catalog.near(la, lo, box) if hazard == "All" or e.hazard == hazard]
                self._at = (lo, la) if found else None
            except ValueError:
                pass
        self._set_list(found)
        if not found:
            self.close()
            message = f"No free disaster images for “{text or hazard}” with this filter."
            if self._refresh:
                message += " Checking the live catalogue…"
            self._say(escape(message), "#B35900")
            raise ValueError(message)
        what = f"for {text}" if text else "in the world"
        self._say(f"<b>{len(found)}</b> event{'s' * (len(found) > 1)} {escape(what)}, newest first. {self.catalog.note}", "#007465")
        if go and (text or hazard != "All"):
            self.open(found[0], self._at)
        else:
            self.overview()
        return found

    def _navigation(self):
        current = self.found.index(self.event) if self.event in self.found else -1
        self.newer.disabled = current <= 0
        self.older.disabled = not self.found or current == len(self.found) - 1
        self.all.disabled = not self.found

    def _set_list(self, found):
        self.list.options = [(f"{e.start:%Y-%m} · {e.title}", e.id) for e in found]
        self.list.value = None
        self.list.layout.height = f"{min(5, max(1, len(found))) * 20 + 8}px"
        self.list.layout.display = "" if found else "none"
        self.found = found
        self._navigation()

    def _picked(self):
        e = next((e for e in self.found if e.id == self.list.value), None)
        if e and e is not self.event:
            self.open(e, self._at)

    def _step(self, n):
        if not self.found:
            return
        k = self.found.index(self.event) + n if self.event in self.found else 0
        if not 0 <= k < len(self.found):
            raise ValueError("This is the newest event of the list." if n < 0 else "This is the oldest event of the list.")
        self.open(self.found[k], self._at)

    def overview(self):
        """Show every event of the list as a point on the map."""
        self._drop_images()
        self._clear_pins()
        if not self.found:
            return
        self.list.value = None
        self._navigation()
        self._say(f"{len(self.found)} matching {'event' if len(self.found) == 1 else 'events'} · Select a marker or a result.")
        country = self.catalog.boundary(self._country)
        pins, places = [], []
        for e in self.found:
            shape = e.area
            if country is not None:
                shape = country.intersection(shape)
            if shape.is_empty:
                continue
            point = next(iter(E.SITES.get(e.id, {}).values()), None)
            p = shapely.Point(point) if point else shape.representative_point()
            places.append((p.y, p.x))
            pin = L.CircleMarker(location=(p.y, p.x), radius=8, color="#fff", weight=2, fill_color=RIGHT, fill_opacity=0.95, name=e.title)
            pin.popup = W.HTML(f"<b>{escape(e.title)}</b><br>{e.when} · {e.images} images")
            pin.on_click(lambda *args, event=e, **kwargs: self._safe(lambda: self.open(event, self._at))())
            pins.append(pin)
        if not pins:
            return
        self._pins = L.LayerGroup(layers=tuple(pins))
        self.host.map.add(self._pins)
        a = np.array(places)
        s, w, n, e = a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()
        if max(n - s, e - w) > 100:
            self.host.map.center, self.host.map.zoom = (15, 10), 2
        else:
            self.host.look_at(s - 0.6, w - 0.6, n + 0.6, e + 0.6)

    def _clear_pins(self):
        if self._pins is not None:
            self.host.map.remove(self._pins)
            self._pins = None

    # ---------------- open one event ----------------
    def open(self, event, at=None):
        """Open an event (its id also works): the best place, the last image before and the first image after."""
        if isinstance(event, str):
            if not any(e.id == event for e in self.catalog.events):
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
        self._origin = lon, lat
        sites = E.SITES.get(event.id, {})
        self.site.options = list(sites.items())
        self.site.value = self._origin if self._origin in sites.values() else None
        self.site.layout.display = "" if sites else "none"
        self.location.layout.display = ""
        self._navigation()
        if event in self.found:
            self.list.value = event.id
        about = escape(re.sub(r"\s+", " ", event.about))
        about = about[:260].rsplit(" ", 1)[0] + "…" if len(about) > 260 else about
        place = self._country or ", ".join(event.countries) or "Sea"
        self.about.value = (
            f'<div class="ss-stat"><b>{escape(event.title)}</b> · {escape(place)}<br>'
            f"{event.source} · {event.images:,} files · Event {event.when}</div>"
            + ('<div class="ss-note">Flood collection · Water may vary by location and date. RGB imagery only.</div>'
               if event.hazard == "Flood" else "")
            + (f'<div class="ss-note">{about}</div>' if about else "")
        )
        if self.host.view.value != "Hide" and self.host._now:
            self.host.view.value = "Hide"
        self.host.compare_box.layout.display = "none"
        if not self.host._base_selected:
            self.host.basemap.value = "Satellite"
        self._recenter()
        return event

    def _recenter(self):
        if not self.event:
            return
        lon, lat = self.site.value or self._origin
        self.host.map.center, self.host.map.zoom = (lat, lon), ZOOM
        size = SIZE
        pixels = self.host.map.pixel_bounds
        if len(pixels) == 2:
            # Include a margin for panning, including wide VS Code and full-screen outputs.
            size = tuple(max(n, int(abs(b - a) * 1.2)) for n, a, b in zip(SIZE, *pixels))
        self.load(self._around(lat, lon, ZOOM, *size), size, new=True)

    @staticmethod
    def _around(lat, lon, zoom, width, height):
        """The view (south, west, north, east) of a map with this centre, zoom and size."""
        deg = 360 / 256 / 2**zoom
        dy = deg * np.cos(np.radians(lat))
        return lat - dy * height / 2, lon - deg * width / 2, lat + dy * height / 2, lon + deg * width / 2

    def _choices(self, keep):
        """Fill the two date lists with the scenes of this view."""
        def choices(group):
            return [(f"{s['date']} · {s['gsd']:.2f} m · {s['cloud']:.0f}%", s["key"]) for s in group]

        left, right = E.choose(self.scenes)
        split = right and left["before"] != right["before"]
        for widget, default in ((self.left, left), (self.right, right)):
            group = [s for s in self.scenes if not split or s["before"] == default["before"]]
            widget.options = choices(group) if default else []
            widget.disabled = len(widget.options) < 2
            widget.layout.display = "" if default else "none"
            if default:
                widget.description = BEFORE if default["before"] else AFTER
                widget.tooltip = "Acquisition date · Ground sample distance · Cloud cover"
        if right and not split:
            self.left.description, self.right.description = "Earlier", "Later"
        keys = {s["key"]: s for s in self.scenes}
        old, new = (keys.get(k) for k in keep)
        if old and new and old["date"] < new["date"] and (not split or old["before"] and not new["before"]):
            left, right = old, new
        self.left.value = left["key"]
        self.right.value = right["key"] if right else None
        self.pair = (left, right)
        self.pick_box.layout.display = ""

    def _sides(self):
        """The person chose another date."""
        if not self.event or None in (self.left.value, self._view):
            return
        keys = {s["key"]: s for s in self.scenes}
        left, right = keys[self.left.value], keys.get(self.right.value)
        if right and left["date"] >= right["date"]:
            self.left.value, self.right.value = (s["key"] for s in self.pair)
            raise ValueError("Choose an earlier date on the left and a later one on the right.")
        self.pair = (left, right)
        self._draw()

    def load(self, bounds, size, new=False):
        """Read the images of a view and put them on the map."""
        with self._hold():
            self._load(bounds, size, new)

    def _load(self, bounds, size, new):
        keep = (None, None) if new else tuple(s and s["key"] for s in self.pair)
        self.scenes = [s for s in self.catalog.scenes(self.event, bounds, self._country) if s["centre"]]
        self._view = (bounds, size)
        if not self.scenes:
            self._clear_view()
            self.pair = (None, None)
            self.pick_box.layout.display = "none"
            self._say("No image at the map centre inside this filter. Use Recenter to return.", "#B35900")
            return
        self._choices(keep)
        self._draw(preview=new)

    def _draw(self, preview=False):
        """Keep remote reads off the notebook event loop. Only the newest view may publish."""
        self._cancel_draw()
        start = time.monotonic()
        bounds, size = self._view
        self.save.disabled = True
        self._say("Loading the selected dates…", "#5F6B7A")
        # Preview at screen resolution, bounded by source detail. Downloads use the source grid.
        metres = (bounds[3] - bounds[1]) * 111320 * np.cos(np.radians(bounds[0])) / size[0]
        finest = min(s["gsd"] for s in self.pair if s)
        k = min(max(0.4, metres / finest), 1.0, 1800 / max(size))
        t, width, height, box = E.view_grid(bounds, int(size[0] * k), int(size[1] * k))
        boundary = self.catalog.boundary(self._country)
        present = [s for s in self.pair if s]
        keys = [(self.event.id, self._country, s["key"], bounds, width, height) for s in present]
        pending = [(key, s) for key, s in zip(keys, present) if key not in self._cache]

        def picture(job):
            key, scene = job
            a = E.read(scene["items"], "EPSG:3857", t, width, height, boundary)
            return key, (E.picture(a), float(np.count_nonzero(a[3]) / a[3].size))

        def fetch():
            if len(pending) == 1:
                return [picture(pending[0])]
            with ThreadPoolExecutor(2) as pool:
                return list(pool.map(picture, pending))

        def publish(results):
            self._cache.update(results)
            values = [self._cache[key] for key in keys]
            while len(self._cache) > 10:
                self._cache.pop(next(iter(self._cache)))
            self._display([v[0] for v in values], box, start, min(v[1] for v in values))

        if not pending:
            return publish([])
        # A previous date must never be left under a newly chosen label.
        if self._shown != [s["key"] for s in present]:
            self._clear_view()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            try:
                return publish(fetch())
            except Exception:
                self._clear_view()
                raise

        async def first_paint():
            # Skip small previews on fast connections and never use them across a border.
            if not (preview and self.event.source == "Maxar" and len(pending) == 2
                    and all(len(s["items"]) == 1 for s in present)
                    and (boundary is None or boundary.covers(self._shape(bounds)))):
                return
            await asyncio.sleep(0.75)
            try:
                pictures = await asyncio.gather(*(
                    asyncio.to_thread(E.overview, s["items"][0]["url"], bounds) for s in present
                ))
            except (OSError, ValueError, RasterioError):
                return
            if all(pictures) and self._drawing is owner:
                self._display(pictures, box, start, 1, provisional=True)

        async def finish():
            quick = loop.create_task(first_paint())
            try:
                results = await asyncio.to_thread(fetch)
                if self._drawing is asyncio.current_task():
                    publish(results)
            except Exception as exc:
                if self._drawing is asyncio.current_task():
                    self._clear_view()
                    self._say(escape(str(exc)), "#C92A2A")
            finally:
                quick.cancel()
                if self._drawing is asyncio.current_task():
                    self._drawing = None

        owner = self._drawing = loop.create_task(finish())

    def _display(self, pictures, box, start, coverage, provisional=False):
        both = len(pictures) == 2
        if not both:
            pictures.append(None)
        self._shown = [s["key"] for s in self.pair if s]
        # Never fill missing disaster pixels with unrelated satellite basemap imagery.
        if self._base_opacity is None:
            self._base_opacity = self.host.base.opacity
        self.host.base.opacity = 0
        fresh = {BEFORE, AFTER} & set(self._images) != {n for n, x in zip((BEFORE, AFTER), pictures) if x}
        for side in list(self._images):
            if fresh:
                self.host.map.remove(self._images.pop(side))
        for side, address, pane in ((BEFORE, pictures[0], "ev_low"), (AFTER, pictures[1], "ev_high")):
            if address is None:
                continue
            if side in self._images:  # the picture changes at its place, so the slider does not jump
                with self._images[side].hold_sync():
                    self._images[side].url, self._images[side].bounds = address, box
            else:
                self._images[side] = L.ImageOverlay(
                    url=address, bounds=box, pane=pane, name=side,
                    opacity=self.host.opacity.value, attribution=E.LICENSE,
                )
                self.host.map.add(self._images[side])
        if fresh:
            self.mode.value = SLIDER
            self.mode.layout.display = "" if both else "none"
        if both:
            labels = ("Earlier", "Later") if self.pair[0]["before"] == self.pair[1]["before"] else (BEFORE, AFTER)
            options = [(SLIDER, SLIDER), (labels[0], BEFORE), (labels[1], AFTER)]
            if tuple(self.mode.options) != tuple(options):
                with self._hold():
                    mode = self.mode.value
                    self.mode.options = options
                    self.mode.value = mode
        self._text(both)
        self._show(self.mode.value)
        self.bar.layout.display = ""
        if provisional:
            self._say("Preview · Loading finer detail…", "#17638A")
            self.title.value = "<b>Preview</b> · " + self.title.value
            return
        self._footprints()
        self.save.disabled = False
        note = " · Gaps in grey" if coverage < 0.999 else ""
        self._say(f"Loaded in {time.monotonic() - start:.1f} s{note}", "#007465")

    def _text(self, both):
        left, right = self.pair
        e = self.event
        one = left or right
        tag = lambda s: f"{s['date']} · {s['gsd']:.2f} m"
        if both:
            text = f"<b>{escape(e.title)}</b> · {e.when}<br>{tag(left)} &nbsp; → &nbsp; {tag(right)}"
            if left["before"] == right["before"]:
                text += f"<br><small>Both images are from {'before' if left['before'] else 'after'} the event.</small>"
        else:
            text = f"<b>{escape(e.title)}</b> · {e.when}<br>Only one image here: {tag(one)}, {'before' if one['before'] else 'after'} the event"
        self.title.value = text + f"<br><small>{E.LICENSE}</small>"
        if both:
            labels = self.mode._options_labels[1:]
            self._labels = (f"{labels[0]} · {left['date']}", f"{labels[1]} · {right['date']}")

    def _footprints(self):
        """Outlines of the two chosen scenes: blue for left, orange for right."""
        import json
        key = tuple(s and s["key"] for s in self.pair)
        if self._lines is not None and self._lines[0] == key:
            return
        boundary = self.catalog.boundary(self._country)
        shapes = []
        for s, color in zip(self.pair, (LEFT, RIGHT)):
            if s:
                every = [i["geom"] for i in self.catalog.items(self.event) if i["key"] == s["key"]]
                g = shapely.simplify(shapely.union_all(every, grid_size=1e-5), 1e-4)
                if boundary is not None:
                    g = boundary.intersection(g)
                shapes.append({"type": "Feature", "properties": {"style": {"color": color}}, "geometry": json.loads(shapely.to_geojson(g))})
        data = {"type": "FeatureCollection", "features": shapes}
        if self._lines is None:
            layer = L.GeoJSON(data=data, style={"fillOpacity": 0, "weight": 2}, name="Image outlines")
            self.host.map.add(layer)
        else:
            layer = self._lines[1]
            layer.data = data
        self._lines = (key, layer)

    # ---------------- layers ----------------
    def _show(self, what):
        """Slider, Before or After. The two pictures stay on the map; only their visibility changes."""
        both = len(self._images) == 2
        for side, layer in self._images.items():
            layer.visible = what in (SLIDER, side) or not both
        if both and what == SLIDER:
            self.host.swipe.show("ev_low", "ev_high", *self._labels)
        elif "ev_low" in self.host.swipe.panes:
            self.host.swipe.hide()

    def opacity(self, value):
        for layer in self._images.values():
            layer.opacity = value

    def _cancel_draw(self):
        if self._drawing:
            if self._drawing is not asyncio.current_task():
                self._drawing.cancel()
            self._drawing = None

    def _clear_view(self):
        self._cancel_draw()
        if "ev_low" in self.host.swipe.panes:
            self.host.swipe.hide()
        for layer in [*self._images.values(), *([self._lines[1]] if self._lines else [])]:
            if layer in self.host.map.layers:
                self.host.map.remove(layer)
        self._images, self._lines, self._shown = {}, None, None
        self.save.disabled = True
        if self._base_opacity is not None:
            self.host.base.opacity = self._base_opacity
            self._base_opacity = None
        self.bar.layout.display = "none"

    def _drop_images(self):
        if self._timer:
            self._timer.cancel()
        self._clear_view()
        self.event, self._view, self.scenes, self.pair = None, None, [], (None, None)
        self.location.layout.display = self.pick_box.layout.display = "none"
        self.about.value = ""

    def close(self):
        """Remove the disaster images. Your Sentinel-2 work stays."""
        self._drop_images()
        self._clear_pins()
        self._navigation()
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
        centre = shapely.Point((w + e) / 2, (s + n) / 2)
        covers = all(any(i["geom"].covers(centre) for i in scene["items"]) for scene in self.pair if scene)
        boundary = self.catalog.boundary(self._country)
        if inside and fine and covers and (boundary is None or boundary.covers(centre)) and (self._images or self._drawing):
            return
        if zoom < MIN_ZOOM:
            self._clear_view()
            self._say("Zoom in to load imagery, or use Recenter.", "#5F6B7A")
            return
        px = lambda span: int(np.clip(span / deg, 300, 2600))
        wide, high = px(e - w), px((n - s) / np.cos(np.radians((n + s) / 2)))
        size = int(wide * 1.25), int(high * 1.25)
        self.load(self._around((n + s) / 2, (w + e) / 2, zoom, *size), size)

    # ---------------- download ----------------
    def download(self):
        """Save this view as GeoTIFF files in metres, with a small text about the source. Returns the zip."""
        if not self.event or not self._view or self.save.disabled or self._drawing or self.host.map.zoom < MIN_ZOOM:
            raise ValueError("Wait for a covered view to finish loading before downloading.")
        b = self.host.map.bounds
        bounds = (*b[0], *b[1]) if len(b) == 2 and self.host.map.zoom >= MIN_ZOOM else self._view[0]
        if not self._shape(self._view[0]).covers(self._shape(bounds)):
            raise ValueError("Wait for this map view to load before downloading.")
        boundary = self.catalog.boundary(self._country)
        folder = Path(self.host.folder)
        folder.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", self.event.id)
        d = Path(mkdtemp(prefix=safe + "_", dir=folder))
        text = [f"{self.event.title} ({self.event.when})", f"Event id: {self.event.id}", ""]
        extent = self._shape(bounds)
        if boundary is not None and not boundary.covers(extent.centroid):
            raise ValueError("Recenter the map inside the selected country.")
        tags = {"EVENT": self.event.id, "COUNTRY_FILTER": self._country or "All"}

        def export(job):
            name, scene = job
            here = {**scene, "items": [i for i in scene["items"] if i["geom"].intersects(extent)]}
            side = "before" if scene["before"] else "after"
            path = d / f"{side}_{scene['date']}_{name}.tif"
            px = E.save_view(here, bounds, path, tags, boundary=boundary)
            return [f"{path.name}: {side} the event, scene {scene['key']}, pixel {px} m",
                    *[f"  {i['url']}" for i in here["items"]]]

        self._say("Downloading source imagery…", "#5F6B7A")
        jobs = [(name, s) for name, s in zip(("left", "right"), self.pair) if s]
        # Save both dates together for small areas. Bound RAM on larger exports.
        span = max(bounds[3] - bounds[1], bounds[2] - bounds[0]) * 111320
        workers = 2 if span < min(s["gsd"] for _, s in jobs) * 3500 else 1
        with ThreadPoolExecutor(workers) as pool:
            for details in pool.map(export, jobs):
                text.extend(details)
        text += [f"Country filter: {self._country or 'All'} (Natural Earth)", f"View (S,W,N,E): {bounds}"]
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
        return shapely.box(bounds[1], bounds[0], bounds[3], bounds[2])

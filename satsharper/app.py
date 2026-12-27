"""The map tool. Everything is on the map: a panel that opens and closes, and a slider to compare 10 m with 2.5 m."""
import datetime, json, os, time, traceback, zipfile

import ipyleaflet as L
import ipywidgets as W
import numpy as np

from . import core
from ._version import __version__
from .model import has_gpu, load_model
from .sources import search_place
from .vector import ACCEPT, HELP, area_of, for_map, read_vector

BLUE, RED, GREEN, GREY, ORANGE, YELLOW = "#1C63B7", "#C92A2A", "#1B7F45", "#5F6B7A", "#B35900", "#FFD400"
SLIDER, LOW, HIGH, HIDE = "Slider", "10 m", "2.5 m", "Hide"
ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/{}/MapServer/tile/{{z}}/{{y}}/{{x}}"
BASEMAPS = {"Satellite": (ESRI.format("World_Imagery"), "Tiles &copy; Esri, Maxar, Earthstar Geographics, and the GIS User Community"),
            "Streets": (ESRI.format("World_Street_Map"), "Tiles &copy; Esri, HERE, Garmin, OpenStreetMap contributors, and the GIS User Community")}
# The panel is always light, also when Colab or Jupyter is dark, so the text can be read.
CSS = """<style>
.satsharper { background:#fff; color:#1F2933; border-radius:6px; font-size:13px;
  --jp-widgets-color:#1F2933; --jp-widgets-label-color:#1F2933; --jp-widgets-readout-color:#1F2933; --jp-widgets-font-size:13px;
  --jp-widgets-input-color:#1F2933; --jp-widgets-input-background-color:#fff; --jp-widgets-input-border-color:#AEB7C2;
  --jp-ui-font-color0:#111; --jp-ui-font-color1:#1F2933; --jp-ui-font-color2:#4A5563; --jp-content-font-color1:#1F2933;
  --jp-layout-color0:#fff; --jp-layout-color1:#fff; --jp-layout-color2:#E9EDF2; --jp-layout-color3:#C9D1DB; --jp-border-color1:#AEB7C2; }
.satsharper input, .satsharper select { color:#1F2933 !important; background-color:#fff !important; color-scheme:light; }
.satsharper .widget-html-content, .satsharper .widget-label { color:#1F2933; line-height:1.4 !important; }
.satsharper .ss-head { background:#EAF2FB !important; color:#1C63B7 !important; text-align:left; font-weight:600; }
.satsharper .ss-plain { background:#E9EDF2 !important; color:#1F2933 !important; }
.satsharper .ss-go { background:#1B7F45 !important; color:#fff !important; font-weight:600; font-size:14px; }
.satsharper .ss-blue { background:#1C63B7 !important; color:#fff !important; }
.satsharper .widget-toggle-button { background:#E9EDF2 !important; color:#1F2933 !important; }
.satsharper .widget-toggle-button.mod-active { background:#1C63B7 !important; color:#fff !important; }
.satsharper button:disabled { opacity:.45; }
.satsharper-map .leaflet-bar a { background-color:#fff !important; color:#1F2933 !important; }
.leaflet-sbs-divider { background:#FFD400 !important; width:3px !important; }
</style>"""


def _button(text, kind="ss-plain", icon="", width="100%", tip=""):
    b = W.Button(description=text, icon=icon, tooltip=tip or text, layout=W.Layout(width=width, height="32px", margin="2px 0"))
    b.add_class(kind)
    return b


def _uploaded(u):
    """Uploaded files as {name: bytes}. ipywidgets 7 gives a dict, 8 gives a tuple."""
    v = u.value
    if isinstance(v, dict):
        return {k: bytes(f["content"]) for k, f in v.items()}
    return {f["name"]: bytes(f["content"]) for f in v}


def _show(widget, yes):
    widget.layout.display = "" if yes else "none"


class SatSharper(W.VBox):
    """Everything can be done with the mouse, or with code:

    m.search("Attabad Lake")            move the map
    m.add_vector("area.shp")            use a vector file as the area
    m.set_box(36.32, 74.87, km=3)       use a square as the area
    m.find_images("2026-08-01", "2026-09-30", cloud=10)     find the images and show the clearest one, 10 m
    m.run()                             make the 2.5 m image and open the slider
    m.compare("2.5 m")                  "Slider", "10 m", "2.5 m" or "Hide"
    m.files                             where the results are
    """

    def __init__(self, source, model=None, center=(36.40, 74.55), zoom=12, folder="satsharper_output"):
        self.source, self.model, self.folder = source, model, folder
        self.area, self.images, self.files = None, [], {}
        self._found, self._searched, self._now, self._own_name = [], "", None, None
        self._layers, self._split = {}, None
        self._build(center, zoom)
        super().__init__(children=[self._css, self.map, self.log_box])
        self.add_class("satsharper-map")

    # ---------------- the screen ----------------
    def _build(self, center, zoom):
        full = W.Layout(width="100%")
        name = {"description_width": "72px"}
        self._css = W.HTML(CSS, layout=W.Layout(height="0px", margin="0", overflow="hidden"))
        self.log_box = W.Output()
        url, credit = BASEMAPS["Satellite"]
        self.base = L.TileLayer(url=url, attribution=credit, name="Basemap", base=True, max_native_zoom=17, max_zoom=20)
        self.map = L.Map(center=center, zoom=zoom, min_zoom=3, max_zoom=20, layers=[self.base], scroll_wheel_zoom=True,
                         panes={"ss_low": {"zIndex": 350, "pointerEvents": "none"}, "ss_high": {"zIndex": 351, "pointerEvents": "none"}},
                         layout=W.Layout(height="620px", width="100%"))
        shape = {"shapeOptions": {"color": YELLOW, "fillOpacity": 0, "weight": 3}}
        self.draw = L.DrawControl(polygon=shape, rectangle=shape, polyline={}, circlemarker={}, circle={}, marker={}, edit=False, remove=False)
        self.draw.on_draw(self._on_draw)

        # search
        self.search_box = W.Text(placeholder="Search a place, or 36.40, 74.55", continuous_update=False, layout=W.Layout(width="230px"))
        self.search_go = _button("", "ss-blue", "search", "38px", "Search")
        self.places = W.Dropdown(options=[], layout=W.Layout(width="100%", display="none"))
        # 1 area
        self.up_area = W.FileUpload(accept=ACCEPT, multiple=True, description="Upload my area", layout=full)
        self.up_area.add_class("ss-plain")
        self.lat = W.FloatText(center[0], description="Latitude", style=name, layout=full)
        self.lon = W.FloatText(center[1], description="Longitude", style=name, layout=full)
        self.km = W.FloatText(3, description="Size (km)", style=name, layout=full)
        self.use = _button("Use this box")
        area = [W.HTML("<b>Draw</b> a box or a polygon with the tools on the left. <b>Or</b> upload a file:"),
                self.up_area, W.HTML(f"<span title='{HELP}' style='color:{GREY}'>All common vector files. For a shapefile, select .shp, .shx, .dbf and .prj together.</span>"),
                W.HTML("<b>Or</b> type the centre:"), self.lat, self.lon, self.km, self.use]
        # 2 image
        today = datetime.date.today()
        self.d0 = W.DatePicker(description="From", value=today - datetime.timedelta(days=365), style=name, layout=full)
        self.d1 = W.DatePicker(description="To", value=today, style=name, layout=full)
        self.cloud = W.IntSlider(10, 0, 80, 5, description="Max cloud %", style={"description_width": "82px"}, layout=full)
        self.find = _button("Find images", "ss-blue")
        self.pick = W.Dropdown(options=[], description="Image", style=name, layout=full)
        image = [self.d0, self.d1, self.cloud, self.find, self.pick]
        # 3 more
        self.basemap = W.ToggleButtons(options=list(BASEMAPS), value="Satellite", style={"button_width": "110px"})
        self.unc = W.Checkbox(False, description="Also save an AI doubt map (slower)", indent=False, layout=full)
        self.up_img = W.FileUpload(accept=".tif,.tiff", multiple=False, description="Use my own 10 m image", layout=full)
        self.up_img.add_class("ss-plain")
        more = [W.HTML("Basemap:"), self.basemap, self.unc, self.up_img, W.HTML(f"<span style='color:{GREY}'>GeoTIFF with red, green, blue, near-infrared.</span>")]

        self._sections = {}
        body = [W.HBox([self.search_box, self.search_go], layout=W.Layout(align_items="center")), self.places]
        for key, title, inside in (("area", "1. Choose your area", area), ("image", "2. Date and image", image), ("more", "More options", more)):
            head, box = _button(title, "ss-head", "chevron-right"), W.VBox(inside, layout=W.Layout(padding="2px 6px 6px", overflow="hidden"))
            head.on_click(lambda _, k=key: self.open_section(k if self._sections[k][1].layout.display == "none" else None))
            self._sections[key] = (head, box)
            body += [head, box]
        self.go = _button("Make it sharper: 10 m to 2.5 m", "ss-go")
        self.go.layout.height = "38px"
        self.bar = W.IntProgress(0, 0, 1, layout=W.Layout(width="100%", display="none"))
        self.msg = W.HTML()
        self._body = W.VBox(body + [self.go, self.bar, self.msg], layout=W.Layout(width="286px", max_height="540px", overflow="hidden auto"))
        self.fold = _button("SatSharper " + __version__, "ss-head", "chevron-down", "286px", "Open or close this panel")
        self.panel = W.VBox([self.fold, self._body], layout=W.Layout(padding="6px"))
        self.panel.add_class("satsharper")
        self.open_section("area")
        self._say("Draw a box on the map. The satellite image comes by itself.")

        # compare, at the bottom of the map
        self.view = W.ToggleButtons(options=[LOW, HIDE], value=LOW, style={"button_width": "62px"})
        self.view_msg = W.HTML()
        self.save = _button("Download", "ss-blue", "download", "110px")
        _show(self.save, False)
        self.compare_box = W.VBox([self.view_msg, W.HBox([self.view, self.save], layout=W.Layout(align_items="center", flex_flow="row wrap"))],
                                  layout=W.Layout(padding="6px 8px", display="none"))
        self.compare_box.add_class("satsharper")

        for c in (self.draw, L.FullScreenControl(position="topleft"), L.WidgetControl(widget=self.panel, position="topright"),
                  L.WidgetControl(widget=self.compare_box, position="bottomleft"), L.ScaleControl(position="bottomright", imperial=False)):
            self.map.add(c)

        self.fold.on_click(lambda _: self.open_panel(self._body.layout.display == "none"))
        self.search_go.on_click(self._safe(self.search_go, self._on_search))
        self.search_box.observe(self._safe(self.search_go, lambda: self.search_box.value.strip() and self._on_search()), "value")
        self.places.observe(lambda c: c["new"] is not None and self._found and self._go_to(self._found[c["new"]]), "value")
        self.up_area.observe(self._safe(self.use, self._on_area_file), "value")
        self.use.on_click(self._safe(self.use, lambda: (self.set_box(self.lat.value, self.lon.value, self.km.value), self._find())))
        self.find.on_click(self._safe(self.find, self._find))
        self.pick.observe(self._safe(self.find, self._on_pick), "value")
        self.up_img.observe(self._safe(self.go, self._on_own), "value")
        self.go.on_click(self._safe(self.go, self.run))
        self.view.observe(lambda c: c["new"] and self._look(c["new"]), "value")
        self.save.on_click(self._safe(self.save, self.download))
        self.basemap.observe(self._on_basemap, "value")

    def _say(self, text, color="#1F2933"):
        self.msg.value = f"<div style='color:{color};line-height:1.45;padding:4px 2px'>{text}</div>" if text else ""

    def _safe(self, button, work):
        """Run a button's work, and show a mistake as a simple sentence."""
        def f(_=None):
            button.disabled = True
            try:
                work()
            except ValueError as e:
                self._say(str(e), RED)
                self.open_panel(True)
            except Exception as e:
                self._say(f"Something went wrong: {type(e).__name__}: {e}", RED)
                self.open_panel(True)
                with self.log_box:
                    traceback.print_exc()
            finally:
                button.disabled = False
                _show(self.bar, False)
        return f

    def open_panel(self, yes=True):
        """Open or close the panel on the map."""
        _show(self._body, yes)
        self.fold.icon = "chevron-down" if yes else "chevron-left"
        self.fold.layout.width = "286px" if yes else "150px"

    def open_section(self, name=None):
        """Open one part of the panel: "area", "image", "more", or None to close all."""
        for k, (head, box) in self._sections.items():
            _show(box, k == name)
            head.icon = "chevron-down" if k == name else "chevron-right"

    def _on_basemap(self, change):
        self.base.url, self.base.attribution = BASEMAPS[change["new"]]

    # ---------------- layers ----------------
    def _put(self, name, layer):
        self._drop(name)
        self._layers[name] = layer
        self.map.add(layer)

    def _drop(self, name):
        self._no_slider()                                             # the slider must not be open while layers change
        old = self._layers.pop(name, None)
        if old is not None and old in self.map.layers:
            self.map.remove(old)

    def _no_slider(self):
        if self._split is not None:
            self.map.remove(self._split)
            self._split = None

    def _look(self, what):
        low, high = self._layers.get(LOW), self._layers.get(HIGH)
        self._no_slider()
        if low is not None:
            low.visible = what in (LOW, SLIDER)
        if high is not None:
            high.visible = what in (HIGH, SLIDER)
        if what == SLIDER and low is not None and high is not None:
            self._split = L.SplitMapControl(left_layer=low, right_layer=high)
            self.map.add(self._split)
        self.view_msg.value = {SLIDER: "<b>&#9664; Left: original 10 m</b> &nbsp;|&nbsp; <b>Right: sharp 2.5 m &#9654;</b><br>Move the yellow line. Zoom in to see more.",
                               LOW: "<b>Original image, 10 m</b> (measured by Sentinel-2)", HIGH: "<b>Sharp image, 2.5 m</b> (fine detail estimated by AI)",
                               HIDE: "The image is hidden."}[what]

    def compare(self, what=SLIDER):
        """"Slider", "10 m", "2.5 m" or "Hide"."""
        if what not in self.view.options:
            raise ValueError(f"Please choose one of: {', '.join(self.view.options)}.")
        if self.view.value == what:
            self._look(what)
        else:
            self.view.value = what

    def _overlay(self, name, a, crs, t, sharp):
        url, box = core.map_overlay(a, crs, t, self._now["look"], sharp)
        self._put(name, L.ImageOverlay(url=url, bounds=box, name=name, pane="ss_high" if sharp else "ss_low"))
        return box

    def _clear_images(self):
        self._drop(LOW)
        self._drop(HIGH)
        self._now, self.files = None, {}
        _show(self.compare_box, False)
        _show(self.save, False)

    def _show_original(self, lr, crs, t, info, stamp, title):
        """Put the real 10 m image on the map, exactly at its place."""
        self._clear_images()
        self._now = dict(lr=lr, crs=crs, t=t, info=info, stamp=stamp, title=title, look=core.stretch_of(lr))
        box = self._overlay(LOW, lr, crs, t, False)
        self.view.options = [LOW, HIDE]
        self.compare(LOW)
        _show(self.compare_box, True)
        return box

    def look_at(self, south, west, north, east, closer=0):
        """Move the map so that this box fills the screen. closer: at least this zoom."""
        wide = max((east - west) / 700, (north - south) / np.cos(np.radians((south + north) / 2)) / 560, 1e-7)   # degrees per screen pixel
        self.map.center = (float((south + north) / 2), float((west + east) / 2))
        self.map.zoom = max(closer, int(np.clip(np.floor(np.log2(360 / 256 / wide)), 3, 17)))

    # ---------------- search ----------------
    def search(self, place):
        """A place name, or "latitude, longitude"."""
        self._say("Searching...", GREY)
        _show(self.places, False)
        self._found = []
        found = search_place(place)
        self.places.options = [(p[0][:90], i) for i, p in enumerate(found)]
        self.places.value = 0
        _show(self.places, len(found) > 1)
        self._found, self._searched = found, place.strip()
        self._go_to(found[0])

    def _on_search(self):
        text = self.search_box.value.strip()
        if text and text == self._searched and self._found:          # Enter and the button came together: ask the service only once
            return self._go_to(self._found[self.places.value or 0])
        self.search(text)

    def _go_to(self, p):
        name, la, lo, box = p
        self.lat.value, self.lon.value = round(la, 6), round(lo, 6)
        if box is None or max(box[2] - box[0], box[3] - box[1]) < 0.02:
            self.map.center, self.map.zoom = (la, lo), 14
        else:
            self.look_at(*box)
        slider = self._split is not None
        self._put("place", L.Marker(location=(la, lo), draggable=False, title=name, name="Place"))
        if slider:
            self._look(SLIDER)
        self.open_section("area")
        self._say(f"&#10004; {name}<br>Now draw a box, or press <b>Use this box</b>.", GREEN)

    # ---------------- area ----------------
    def _set_area(self, geom, text):
        x0, y0, x1, y1 = core.bounds_of(geom)
        w, h = (x1 - x0) * 111.32 * np.cos(np.radians((y0 + y1) / 2)), (y1 - y0) * 110.6
        self.area, self.images, self.pick.options, self._own_name = None, [], [], None
        self._clear_images()
        if max(w, h) > core.MAX_KM:
            raise ValueError(f"{text}: about {w:.1f} x {h:.1f} km. This is too large. Please draw a smaller box on the map, under {core.MAX_KM} km on each side.")
        if max(w, h) < 0.08:
            raise ValueError(f"{text}: this is too small. Please choose a bigger area.")
        self.area = geom
        self._say(f"&#10004; {text}: about {w:.1f} x {h:.1f} km.", GREEN)

    def set_box(self, lat, lon, km=3):
        """A square area around one point."""
        if not km > 0:
            raise ValueError("The size must be more than 0 km.")
        a, b = km / 2 / 110.6, km / 2 / (111.32 * np.cos(np.radians(lat)))
        x0, x1, y0, y1 = lon - b, lon + b, lat - a, lat + a
        geom = {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}
        self._set_area(geom, "Box")
        self._draw_area({"type": "Feature", "properties": {}, "geometry": geom})
        self.look_at(y0, x0, y1, x1)

    def add_vector(self, files, crs=None):
        """A vector file: "area.shp", "area.geojson", "area.kml", ... or uploaded files as {name: bytes}."""
        g = read_vector(files, crs)
        geom, kind = area_of(g)
        name = os.path.basename(files if isinstance(files, (str, os.PathLike)) else next((n for n in files if n.lower().endswith(".shp")), next(iter(files))))
        self._draw_area(for_map(g))                                  # show it also when it is too large
        x0, y0, x1, y1 = g.total_bounds
        if kind == "point":
            lo, la = geom["coordinates"][:2]
            self.lat.value, self.lon.value = round(la, 6), round(lo, 6)
            self.map.center, self.map.zoom = (la, lo), 14
            self.area = None
            self._clear_images()
            self._say(f"&#10004; {name} is one point. Choose the size in km, then press <b>Use this box</b>.", GREEN)
            return
        self.look_at(y0, x0, y1, x1)
        self._set_area(geom, name + (" (the box around your lines or points)" if kind == "box" else ""))

    def _draw_area(self, data):
        self.draw.clear()
        self._put("area", L.GeoJSON(data=data, style={"color": YELLOW, "fillOpacity": 0, "weight": 3},
                                    point_style={"radius": 5, "color": YELLOW}, name="My area"))

    def _on_area_file(self):
        files = _uploaded(self.up_area)
        if files:
            self._say("Reading your file...", GREY)
            self.add_vector(files)
            if self.area:
                self._find()

    def _on_draw(self, control=None, action=None, geo_json=None, **_):
        g = geo_json[0] if isinstance(geo_json, list) and geo_json else geo_json
        if action in ("created", "create") and g:
            def work():
                self._draw_area({"type": "Feature", "properties": {}, "geometry": g["geometry"]})      # only one area at a time
                self._set_area(g["geometry"], "Your drawing")
                self._find()
            self._safe(self.go, work)()

    # ---------------- image ----------------
    def _find(self):
        self.find_images(self.d0.value, self.d1.value, self.cloud.value)

    def find_images(self, start, end, cloud=10):
        """Find Sentinel-2 images of the area between two dates, and show the clearest one."""
        if not self.area:
            raise ValueError("First choose an area: draw a box on the map.")
        if not start or not end or str(start) >= str(end):
            raise ValueError("The first date must be before the second date.")
        self._say("Looking for the clearest satellite image of your area. This can take up to a minute...", GREY)
        found = self.source.find(self.area, str(start), str(end), 100)
        self.pick.options = []
        if not found:
            self.open_section("image")
            raise ValueError("No satellite image was found. Please use a longer time.")
        good = [i for i in found if i["clear"] >= 1 - cloud / 100]
        self.images, self._own_name, self._enough = good or found, None, bool(good)
        self.pick.options = [(f"{i['date'][:10]}  clear {i['clear'] * 100:.0f}%", i["id"]) for i in self.images]
        self.pick.value = self.images[0]["id"]                       # this also shows it on the map

    def _on_pick(self):
        i = next((i for i in self.images if i["id"] == self.pick.value), None)
        if not i:
            return
        self._say(f"Bringing the real image of {i['date'][:10]} to the map...", GREY)
        lr, crs, t = self.source.fetch(i["id"], self.area)
        self._show_original(lr, crs, t, {"Image": i["id"], "Date (UTC)": i["date"], "Source": self.source.label}, i["date"][:10], i["date"])
        self.open_section("image")
        if self._enough:
            self._say(f"&#10004; This is the real 10 m image of <b>{i['date'][:10]}</b>. Now press the green button.", GREEN)
        else:
            self._say(f"No image has less cloud than your limit. This one is {i['clear'] * 100:.0f}% clear ({i['date'][:10]}). "
                      "You can go on, or change the dates.", ORANGE)

    def use_image(self, path):
        """Use your own 10 m GeoTIFF (red, green, blue, near-infrared)."""
        with open(path, "rb") as f:
            self._own(os.path.basename(path), f.read())

    def _own(self, name, data):
        self._say("Reading your image...", GREY)
        lr, crs, t = core.read_low_res(data)
        if max(lr.shape[1:]) * 10 > core.MAX_KM * 1000:
            raise ValueError(f"Your image is too large. Please keep each side under {core.MAX_KM} km.")
        self._drop("area")
        self.draw.clear()
        self.area, self.images, self.pick.options = None, [], []
        self._own_name = name
        box = self._show_original(lr, crs, t, {"Image": name}, "my_image", name)
        self.look_at(box[0][0], box[0][1], box[1][0], box[1][1])
        self._say(f"&#10004; Your image is on the map: {name}. Now press the green button.", GREEN)

    def _on_own(self):
        for name, data in _uploaded(self.up_img).items():
            self._own(name, data)

    # ---------------- run ----------------
    def run(self, uncertainty=None):
        """Make the 2.5 m image, check it, save it, and open the slider on the map."""
        t0 = time.time()
        if not self._now:
            raise ValueError("First draw a box on the map, so that there is an image to make sharper.")
        lr, crs, t, info = (self._now[k] for k in ("lr", "crs", "t", "info"))
        slow = ""
        if self.model is None:
            self._say("Loading the AI model. This is only slow the first time...", GREY)
            self.model = load_model()
            if not has_gpu():
                slow = "<br>There is no GPU, so this is slow. In Colab: Runtime > Change runtime type > T4 GPU."
        _show(self.bar, True)

        def progress(i, n):
            self.bar.max, self.bar.value = n, i
            self._say(f"The AI is working: part {i} of {n}{slow}", GREY)
        self.bar.value = 0
        self._say("The AI is working..." + slow, GREY)
        hr = core.super_resolve(lr, self.model, progress=progress)

        d = os.path.join(self.folder, f"{self._now['stamp']}_{time.strftime('%H%M%S')}")
        n = 1
        while os.path.exists(d + ("" if n == 1 else f"_{n}")):
            n += 1
        d += "" if n == 1 else f"_{n}"
        os.makedirs(d)
        p = lambda name: os.path.join(d, name)
        low, high, t4 = p("original_10m.tif"), p("sharp_2_5m.tif"), t * core.Affine.scale(1 / core.SCALE)
        core.save_tif(low, lr, crs, t, core.NAMES, info)
        core.save_tif(high, hr, crs, t4, core.NAMES, {**info, "NOTE": "Detail finer than 10 m is estimated by AI (LDSR-S2)"})
        files = {"original": low, "sharp": high, "report": p("check_report.txt"), "picture": p("before_after.png")}
        if self.unc.value if uncertainty is None else uncertainty:
            files["uncertainty"] = p("ai_uncertainty_2_5m.tif")
            core.save_tif(files["uncertainty"], core.uncertainty(lr, self.model, progress=progress), crs, t4, ["standard deviation of 5 AI runs"])
        self._say("Saving, and checking that nothing moved...", GREY)
        c = core.check(low, high)
        text, good = core.report_text(c, info)
        with open(files["report"], "w", encoding="utf-8") as f:
            f.write(text)
        if self.area:
            files["area"] = p("area.geojson")
            with open(files["area"], "w") as f:
                json.dump({"type": "Feature", "properties": {}, "geometry": self.area}, f)
        core.picture(lr, hr, files["picture"], self._now["title"])
        z = d + ".zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as f:
            for name in sorted(os.listdir(d)):
                f.write(p(name), name)
        self.files = {**files, "zip": z}

        box = self._overlay(HIGH, hr, crs, t4, True)
        self.view.options = [SLIDER, LOW, HIGH, HIDE]
        self.compare(SLIDER)
        _show(self.save, True)
        _show(self.bar, False)
        self.look_at(box[0][0], box[0][1], box[1][0], box[1][1], closer=16)        # 10 m and 2.5 m look the same from far away
        self.open_section(None)
        self._say(f"&#10004; Done in {time.time() - t0:.0f} seconds.<br>Shift on the map: {c['corner_shift_m']:.2f} m. "
                  f"Mean difference from the measured values: {c['mean_error']:.6f}.<br>"
                  + ("<b>Check passed: place and measured values were kept.</b>" if good else "<b>Please open check_report.txt: something changed.</b>")
                  + "<br>The detail inside each 10 m pixel is estimated by AI.", GREEN if good else RED)
        self.open_panel(not good)                                    # leave the whole map free for the slider

    def download(self):
        """Download the zip (Colab), or say where it is."""
        if not self.files:
            raise ValueError("There is no result yet.")
        try:
            from google.colab import files
            files.download(self.files["zip"])
        except ImportError:
            self.open_panel(True)
            self._say(f"The file is ready: {self.files['zip']}", GREEN)

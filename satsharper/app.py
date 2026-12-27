"""The map tool. Everything is on the map: a panel that opens and closes, and a slider to compare 10 m with 2.5 m."""

import datetime, json, os, time, zipfile
from html import escape
from pathlib import Path
from tempfile import mkdtemp
from urllib.parse import quote
from .validation import reduced_resolution

import ipyleaflet as L
import ipywidgets as W
import numpy as np

from . import core
from ._version import __version__
from .model import resolve
from .sources import search_place
from .vector import ACCEPT, HELP, area_of, for_map, read_vector

BLUE, RED, GREEN, GREY, ORANGE, YELLOW = "#17638A", "#C92A2A", "#007465", "#5F6B7A", "#B35900", "#FFCB57"
SLIDER, LOW, HIGH, HIDE = "Slider", "10 m", "2.5 m", "Hide"
ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/{}/MapServer/tile/{{z}}/{{y}}/{{x}}"
BASEMAPS = {
    "Satellite": (
        ESRI.format("World_Imagery"),
        "Tiles &copy; Esri, Maxar, Earthstar Geographics, and the GIS User Community",
    ),
    "Streets": (
        ESRI.format("World_Street_Map"),
        "Tiles &copy; Esri, HERE, Garmin, OpenStreetMap contributors, and the GIS User Community",
    ),
}
# The panel is always light, also when Colab or Jupyter is dark, so the text can be read.
CSS = """<style>
.satsharper { background:#fff; color:#1F2933; border-radius:6px; font-size:13px;
  --jp-widgets-color:#1F2933; --jp-widgets-label-color:#1F2933; --jp-widgets-readout-color:#1F2933; --jp-widgets-font-size:13px;
  --jp-widgets-input-color:#1F2933; --jp-widgets-input-background-color:#fff; --jp-widgets-input-border-color:#AEB7C2;
  --jp-ui-font-color0:#111; --jp-ui-font-color1:#1F2933; --jp-ui-font-color2:#4A5563; --jp-content-font-color1:#1F2933;
  --jp-layout-color0:#fff; --jp-layout-color1:#fff; --jp-layout-color2:#E9EDF2; --jp-layout-color3:#C9D1DB; --jp-border-color1:#AEB7C2; }
.satsharper input, .satsharper select { color:#1F2933 !important; background-color:#fff !important; color-scheme:light; }
.satsharper .widget-html-content, .satsharper .widget-label { color:#1F2933; line-height:1.4 !important; }
.satsharper .ss-head { background:#EAF2FB !important; color:#17638A !important; text-align:left; font-weight:600; }
.satsharper .ss-plain { background:#E9EDF2 !important; color:#1F2933 !important; }
.satsharper .ss-go { background:#007465 !important; color:#fff !important; font-weight:600; font-size:14px; }
.satsharper .ss-blue { background:#17638A !important; color:#fff !important; }
.satsharper .widget-toggle-button { background:#E9EDF2 !important; color:#1F2933 !important; }
.satsharper .widget-toggle-button.mod-active { background:#17638A !important; color:#fff !important; }
.satsharper button:disabled { opacity:.45; }
.satsharper-map .leaflet-bar a { background-color:#fff !important; color:#1F2933 !important; }
.satsharper-map .leaflet-sbs-divider { background:#FFCB57 !important; width:3px !important; }
 .satsharper-map .satsharper {
  font-family: system-ui, sans-serif; border-radius: 14px; box-shadow: 0 3px 20px #0a28302b;
  border: 1px solid #d2e1e6; overflow: hidden; max-width: min(80vw,396px);
}
.satsharper-map .satsharper button {border-radius:7px;transition:background-color .13s,filter .13s;font-size:13px;}
.satsharper-map .satsharper button:hover { filter:brightness(.95); }
.satsharper-map .satsharper button:focus-visible {outline:2px solid #117da1;outline-offset:-2px}
.satsharper-map .satsharper input:not([type=checkbox]),.satsharper-map .satsharper select {
  border:1px solid #c1d2db; border-radius:6px; padding-inline:8px; min-width:0; }
.satsharper .ss-top {background:#102f41 !important;color:white !important;text-align:left;
  font-size:15px !important;font-weight:650;padding-inline:13px;letter-spacing:.15px}
.satsharper .ss-head {background:#eff5f7 !important;color:#143b4d !important;padding-left:10px}
.satsharper .ss-plain {background:#e7eff2 !important;color:#153749 !important;}
.satsharper .ss-head i,.satsharper .ss-top i {margin-right:8px}
.satsharper .ss-stat {background:#e8f6f3;border-left:3px solid #007465;padding:7px 10px;border-radius:5px;
  color:#174940;font-variant-numeric:tabular-nums;}
.satsharper .widget-html-content {white-space:normal;overflow-wrap:anywhere;}
.satsharper-map .satsharper .widget-toggle-buttons {margin:0;}
.satsharper-map .satsharper .widget-toggle-buttons button {margin:2px 1px;}
.satsharper-map .satsharper .widget-label {font-size:12px;font-weight:500;text-align:left;}
.satsharper-map .satsharper .widget-button,.satsharper-map .satsharper .widget-html,
.satsharper-map .satsharper .widget-hbox,.satsharper-map .satsharper .widget-vbox {flex-shrink:0}
.satsharper-map .leaflet-widgetcontrol:has(.satsharper) {border:0;box-shadow:none;background:transparent;}
.satsharper-map .leaflet-bar {border-radius:8px;overflow:hidden}
.satsharper-map .leaflet-container {font-family:system-ui,sans-serif;background:#dce7e9;}
</style>"""


def _button(text, kind="ss-plain", icon="", width="100%", tip=""):
    b = W.Button(
        description=text,
        icon=icon,
        tooltip=tip or text,
        layout=W.Layout(width=width, height="32px", margin="2px 0"),
    )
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

    def __init__(
        self,
        source,
        model=None,
        center=(36.40, 74.55),
        zoom=12,
        folder="satsharper_output",
        method="cpu",
        seed=42,
    ):
        self.source, self.model, self.folder = source, model, folder
        self.seed, self._initial_method = seed, method
        self._selecting = False
        self.audit = {}
        self._bounds = None
        self._cache = {}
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
        self.base = L.TileLayer(
            url=url, attribution=credit, name="Basemap", base=True, max_native_zoom=17, max_zoom=20
        )
        self.map = L.Map(
            center=center,
            zoom=zoom,
            min_zoom=3,
            max_zoom=20,
            layers=[self.base],
            scroll_wheel_zoom=True,
            panes={
                "ss_low": {"zIndex": 350, "pointerEvents": "none"},
                "ss_high": {"zIndex": 351, "pointerEvents": "none"},
            },
            layout=W.Layout(height="660px", width="100%"),
        )
        shape = {"shapeOptions": {"color": YELLOW, "fillOpacity": 0, "weight": 3}}
        self.draw = L.DrawControl(
            polygon=shape,
            rectangle=shape,
            polyline={},
            circlemarker={},
            circle={},
            marker={},
            edit=False,
            remove=False,
        )
        self.draw.on_draw(self._on_draw)

        # search
        self.search_box = W.Text(
            placeholder="Search a place, or 36.40, 74.55",
            continuous_update=False,
            layout=W.Layout(flex="1 1 auto", width="auto", min_width="0px"),
        )
        self.search_go = _button("Find", "ss-blue", "", "54px", "Search")
        self.places = W.Dropdown(options=[], layout=W.Layout(width="100%", display="none"))
        # 1 area
        self.up_area = W.FileUpload(accept=ACCEPT, multiple=True, description="Upload my area", layout=full)
        self.up_area.add_class("ss-plain")
        self.lat = W.FloatText(center[0], description="Latitude", style=name, layout=full)
        self.lon = W.FloatText(center[1], description="Longitude", style=name, layout=full)
        self.km = W.FloatText(3, description="Size (km)", style=name, layout=full)
        self.use = _button("Load box", "ss-blue", "crop", "49%")
        self.here = _button("Map centre", "ss-plain", "crosshairs", "49%")
        self.reset = _button("Reset", "ss-plain", "refresh", "32%")
        self.fit = _button("Fit area", "ss-plain", "expand", "32%")
        self.inspect_button = W.ToggleButton(
            description="Inspect",
            icon="eyedropper",
            tooltip="Click a source pixel for reflectance",
            layout=W.Layout(width="34%", height="32px", margin="2px 0"),
        )
        self.inspect_button.add_class("ss-plain")
        self.readout = W.HTML(layout=W.Layout(display="none", margin="2px"))
        self.summary = W.HTML(layout=W.Layout(display="none", margin="3px 0"))

        def row(*widgets):
            return W.HBox(widgets, layout=W.Layout(align_items="center", justify_content="space-between"))

        self.auto = W.Checkbox(True, description="Find scenes after drawing", indent=False, layout=full)
        area = [
            W.HTML("Draw a rectangle or polygon on the left, or enter a centre and side length."),
            self.lat,
            self.lon,
            self.km,
            row(self.here, self.use),
            self.auto,
            self.up_area,
            W.HTML(f"<small title='{HELP}'>GeoJSON, KML, GeoPackage or a full shapefile</small>"),
        ]
        today = datetime.date.today()
        self.d0 = W.DatePicker(
            description="From", value=today - datetime.timedelta(days=90), style=name, layout=full
        )
        self.d1 = W.DatePicker(description="Through", value=today, style=name, layout=full)
        self.cloud = W.IntSlider(
            10, 0, 100, 5, description="Exclude %", style=name, continuous_update=False, layout=full
        )
        self.find = _button("Find scenes", "ss-blue", "search")
        self.pick = W.Dropdown(options=[], description="Scene", style=name, layout=full)
        image = [
            self.d0,
            self.d1,
            self.cloud,
            W.HTML("<small>Maximum excluded area, including clouds and shadows. Dates use UTC.</small>"),
            self.find,
            self.pick,
        ]
        self.basemap = W.ToggleButtons(
            options=list(BASEMAPS), value="Satellite", style={"button_width": "110px"}
        )
        self.opacity = W.FloatSlider(
            value=1,
            min=0,
            max=1,
            step=0.05,
            description="Opacity",
            style=name,
            layout=full,
            readout_format=".0%",
            continuous_update=False,
        )
        self.unc = W.Checkbox(False, description="Save spread across 5 AI runs", indent=False, layout=full)
        self.proxy = W.Checkbox(
            self.model is None and self._initial_method == "cpu",
            description="Test reconstruction at 10 m",
            indent=False,
            layout=full,
        )
        self.up_img = W.FileUpload(
            accept=".tif,.tiff", multiple=False, description="Open 10 m GeoTIFF", layout=full
        )
        self.up_img.add_class("ss-plain")
        self.encoding = W.Dropdown(
            options=[
                ("Auto · metadata / dtype", "auto"),
                ("Reflectance", "reflectance"),
                ("DN ÷ 10,000", "scaled"),
                ("(DN − 1000) ÷ 10,000", "offset"),
            ],
            description="Values",
            style=name,
            layout=full,
        )
        self.method = W.Dropdown(
            options=[("Custom model", "custom")]
            if self.model is not None
            else [("CPU · Bicubic", "cpu"), ("AI · OpenSR", "opensr")],
            value="custom" if self.model is not None else self._initial_method,
            description="Method",
            style=name,
            layout=full,
        )
        self.hint = W.HTML(layout=W.Layout(margin="0px 3px"))
        more = [
            self.basemap,
            self.opacity,
            self.proxy,
            self.unc,
            W.HTML(
                "<small>The 40 m to 10 m test uses your input as a reference. It cannot verify 2.5 m detail.</small>"
            ),
        ]
        upload = [
            W.HTML("Use four bands in order<br><b>Red · Green · Blue · NIR</b>"),
            self.encoding,
            self.up_img,
            W.HTML(
                "<small>North-up, 10 m grid, up to 1000 × 1000 pixels. Mask clouds before uploading.</small>"
            ),
        ]
        self._sections = {}
        body = [
            row(self.search_box, self.search_go),
            self.places,
            row(self.fit, self.inspect_button, self.reset),
            self.summary,
        ]
        for key, title, inside in (
            ("area", "Area of interest", area),
            ("image", "Sentinel-2 scenes", image),
            ("upload", "Local GeoTIFF", upload),
            ("more", "Layers and checks", more),
        ):
            head, box = (
                _button(title, "ss-head", "chevron-right"),
                W.VBox(inside, layout=W.Layout(padding="2px 6px 6px", overflow="hidden")),
            )
            head.on_click(
                lambda _, k=key: self.open_section(k if self._sections[k][1].layout.display == "none" else None)
            )
            self._sections[key] = (head, box)
            body += [head, box]
        self.go = _button("Create 2.5 m estimate", "ss-go", "play")
        self.go.layout.height = "38px"
        self.bar = W.IntProgress(0, 0, 1, layout=W.Layout(width="100%", display="none"))
        self.msg = W.HTML()
        self._body = W.VBox(
            body + [self.method, self.hint, self.go, self.bar, self.msg],
            layout=W.Layout(width="292px", max_width="76vw", max_height="562px", overflow="hidden auto"),
        )
        self.fold = _button(
            "SatSharper    /    " + __version__, "ss-top", "chevron-down", "100%", "Open or close this panel"
        )
        self.panel = W.VBox([self.fold, self._body], layout=W.Layout(padding="6px"))
        self.panel.add_class("satsharper")
        self.open_section(None)
        self._method_change()
        self._say("Draw a rectangle on the map to find a scene, or open a local GeoTIFF.")

        # compare, at the bottom of the map
        self.view = W.ToggleButtons(options=[LOW, HIDE], value=LOW, style={"button_width": "62px"})
        self.view_msg = W.HTML()
        self.save = _button("Download", "ss-blue", "download", "110px")
        _show(self.save, False)
        self.compare_box = W.VBox(
            [
                self.view_msg,
                self.readout,
                W.HBox([self.view, self.save], layout=W.Layout(align_items="center", flex_flow="row wrap")),
            ],
            layout=W.Layout(padding="6px 8px", display="none", max_width="min(86vw,410px)"),
        )
        self.compare_box.add_class("satsharper")

        for c in (
            self.draw,
            L.FullScreenControl(position="topleft"),
            L.WidgetControl(widget=self.panel, position="topright"),
            L.WidgetControl(widget=self.compare_box, position="bottomleft"),
            L.ScaleControl(position="bottomright", imperial=False, max_width=105),
        ):
            self.map.add(c)

        self.reset.on_click(lambda _: self.clear())
        self.here.on_click(lambda _: self._centre())
        self.fit.on_click(self._safe(self.fit, self.fit_area))
        self.inspect_button.observe(lambda c: self._inspect_state(c["new"]), "value")
        self.map.on_interaction(self._inspect)
        self.opacity.observe(lambda c: self._opacity(c["new"]), "value")
        self.method.observe(self._method_change, "value")
        self.fold.on_click(lambda _: self.open_panel(self._body.layout.display == "none"))
        self.search_go.on_click(self._safe(self.search_go, self._on_search))
        self.search_box.observe(
            self._safe(self.search_go, lambda: self.search_box.value.strip() and self._on_search()), "value"
        )
        self.places.observe(
            lambda c: c["new"] is not None and self._found and self._go_to(self._found[c["new"]]), "value"
        )
        self.up_area.observe(self._safe(self.use, self._on_area_file), "value")
        self.use.on_click(
            self._safe(
                self.use, lambda: (self.set_box(self.lat.value, self.lon.value, self.km.value), self._find())
            )
        )
        self.find.on_click(self._safe(self.find, self._find))
        self.pick.observe(
            lambda c: None if self._selecting else self._safe(self.find, self._on_pick)(), "value"
        )
        self.up_img.observe(self._safe(self.go, self._on_own), "value")
        self.go.on_click(self._safe(self.go, self.run))
        self.view.observe(lambda c: c["new"] and self._look(c["new"]), "value")
        self.save.on_click(self._safe(self.save, self.download))
        self.basemap.observe(self._on_basemap, "value")

    def _say(self, text, color="#1F2933"):
        self.msg.value = (
            f"<div style='color:{color};line-height:1.45;padding:4px 2px'>{text}</div>" if text else ""
        )

    def _safe(self, button, work):
        """Run a button's work, and show a mistake as a simple sentence."""

        def f(_=None):
            button.disabled = True
            try:
                work()
            except ValueError as e:
                self._say(escape(str(e)), RED)
                self.open_panel(True)
            except Exception as e:
                self._say(f"{type(e).__name__} · {escape(str(e).split(chr(63))[0][:220])}", RED)
                self.open_panel(True)

            finally:
                button.disabled = False
                _show(self.bar, False)

        return f

    def open_panel(self, yes=True):
        """Open or close the panel on the map."""
        _show(self._body, yes)
        self.fold.icon = "chevron-down" if yes else "chevron-left"
        self.fold.layout.width = "100%" if yes else "178px"

    def open_section(self, name=None):
        """Open one part of the panel: "area", "image", "more", or None to close all."""
        for k, (head, box) in self._sections.items():
            _show(box, k == name)
            head.icon = "chevron-down" if k == name else "chevron-right"

    def _method_change(self, change=None):
        cpu = self.method.value == "cpu"
        self.unc.disabled = cpu
        if cpu:
            self.unc.value = False
        if change:
            self.proxy.value = cpu
        self.hint.value = (
            "<small>"
            + (
                "Fast interpolation · no AI or GPU required"
                if cpu
                else "OpenSR · optional 1.13 GB model, slower on CPU"
                if self.method.value == "opensr"
                else "Using your supplied model"
            )
            + "</small>"
        )

    def _opacity(self, value):
        for k in (LOW, HIGH):
            if k in self._layers:
                self._layers[k].opacity = value

    def _centre(self):
        self.lat.value, self.lon.value = [round(x, 6) for x in self.map.center]

    def fit_area(self):
        """Return to the current scene or polygon."""
        if self._bounds:
            self.look_at(*self._bounds)
        elif self.area:
            w, s, e, n = core.bounds_of(self.area)
            self.look_at(s, w, n, e)
        else:
            self._say("Choose an area or load a GeoTIFF first.")

    def _inspect_state(self, enabled):
        _show(self.readout, enabled)
        self.readout.value = "Click a pixel for its original reflectance." if enabled else ""
        if enabled and self._now:
            self.open_panel(False)

    def _inspect(self, **event):
        if not self.inspect_button.value or event.get("type") != "click" or not self._now:
            return
        from rasterio.warp import transform
        from rasterio.transform import rowcol

        lat, lon = event["coordinates"]
        x, y = transform("EPSG:4326", self._now["crs"], [lon], [lat])
        r, c = rowcol(self._now["t"], x[0], y[0])
        a = self._now["lr"]
        if not (0 <= r < a.shape[1] and 0 <= c < a.shape[2]) or not a[0, r, c]:
            self.readout.value = "No valid source pixel here."
            return
        values = " · ".join(f"{k} {v:.4f}" for k, v in zip(("R", "G", "B", "NIR"), a[:, r, c]))
        self.readout.value = f"<b>10 m reflectance</b> · {lat:.5f}, {lon:.5f}<br>{values}"

    def clear(self):
        """Reset layers and drawing state without deleting exports."""
        self._clear_images()
        self._cache.clear()
        self.draw.clear()
        self._drop("area")
        self._drop("place")
        self.area, self.images, self.pick.options = None, [], []
        self.inspect_button.value = False
        self._found = []
        self.search_box.value = ""
        _show(self.places, False)
        self.open_section(None)
        self._say("Draw an area or open a GeoTIFF.")

    def _on_basemap(self, change):
        self.base.url, self.base.attribution = BASEMAPS[change["new"]]

    # ---------------- layers ----------------
    def _put(self, name, layer):
        self._drop(name)
        self._layers[name] = layer
        self.map.add(layer)

    def _drop(self, name):
        self._no_slider()  # the slider must not be open while layers change
        old = self._layers.pop(name, None)
        if old is not None and old in self.map.layers:
            self.map.remove(old)

    def _no_slider(self):
        if self._split is not None:
            self.map.remove(self._split)
            self._split = None
            for key in (LOW, HIGH):
                layer = self._layers.get(key)
                if layer is not None and layer not in self.map.layers:
                    self.map.add(layer)

    def _look(self, what):
        low, high = self._layers.get(LOW), self._layers.get(HIGH)
        self._no_slider()
        if low is not None:
            low.visible = what in (LOW, SLIDER)
        if high is not None:
            high.visible = what in (HIGH, SLIDER)
        if what == SLIDER and low is not None and high is not None:
            # SplitMapControl supplies its own layer views. Avoid duplicate
            # overlays (which otherwise also double the chosen opacity).
            self.map.layers = tuple(x for x in self.map.layers if x not in (low, high))
            self._split = L.SplitMapControl(left_layer=low, right_layer=high)
            self.map.add(self._split)
        self.view_msg.value = {
            SLIDER: "<b>10 m source</b> &nbsp; · &nbsp; Drag to compare &nbsp; · &nbsp; <b>2.5 m estimate</b>",
            LOW: "<b>Original · 10 m</b> &nbsp; RGB preview",
            HIGH: "<b>2.5 m grid</b> · Estimated detail",
            HIDE: "The image is hidden.",
        }[what]

    def compare(self, what=SLIDER):
        """ "Slider", "10 m", "2.5 m" or "Hide"."""
        if what not in self.view.options:
            raise ValueError(f"Please choose one of: {', '.join(self.view.options)}.")
        if self.view.value == what:
            self._look(what)
        else:
            self.view.value = what

    def _overlay(self, name, a, crs, t, sharp):
        url, box = core.map_overlay(a, crs, t, self._now["look"], sharp)
        self._put(
            name,
            L.ImageOverlay(
                url=url,
                bounds=box,
                name=name,
                opacity=self.opacity.value,
                pane="ss_high" if sharp else "ss_low",
            ),
        )
        return box

    def _clear_images(self):
        self._drop(LOW)
        self._drop(HIGH)
        self._now, self.files, self.audit, self._bounds = None, {}, {}, None
        self.readout.value = ""
        _show(self.summary, False)
        _show(self.compare_box, False)
        _show(self.save, False)

    def _show_original(self, lr, crs, t, info, stamp, title):
        """Put the real 10 m image on the map, exactly at its place."""
        self._clear_images()
        self._now = dict(lr=lr, crs=crs, t=t, info=info, stamp=stamp, title=title, look=core.stretch_of(lr))
        box = self._overlay(LOW, lr, crs, t, False)
        self._bounds = (*box[0], *box[1])
        self.summary.value = (
            f'<div class="ss-stat"><b>{escape(str(title)[:40])}</b><br>'
            f"{lr.shape[2]} × {lr.shape[1]} px · 10 m · {(lr[0] > 0).mean():.1%} valid</div>"
        )
        _show(self.summary, True)
        self.view.options = [LOW, HIDE]
        self.compare(LOW)
        _show(self.compare_box, True)
        return box

    def look_at(self, south, west, north, east, closer=0):
        """Move the map so that this box fills the screen. closer: at least this zoom."""
        wide = max(
            (east - west) / 700, (north - south) / np.cos(np.radians((south + north) / 2)) / 560, 1e-7
        )  # degrees per screen pixel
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
        if (
            text and text == self._searched and self._found
        ):  # Enter and the button came together: ask the service only once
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
        self._say(f"&#10004; {escape(name)}<br>Now draw a box, or press <b>Load box</b>.", GREEN)

    # ---------------- area ----------------
    def _set_area(self, geom, text):
        x0, y0, x1, y1 = core.bounds_of(geom)
        w, h = (x1 - x0) * 111.32 * np.cos(np.radians((y0 + y1) / 2)), (y1 - y0) * 110.6
        self.area, self.images, self.pick.options, self._own_name = None, [], [], None
        self._clear_images()
        if max(w, h) > core.MAX_KM:
            raise ValueError(
                f"{text}: about {w:.1f} x {h:.1f} km. This is too large. Please draw a smaller box on the map, under {core.MAX_KM} km on each side."
            )
        if not (-180 <= x0 < x1 <= 180 and -85 <= y0 < y1 <= 85):
            raise ValueError("Choose an area inside the web map bounds, away from the date line.")
        if min(w, h) < 0.08:
            raise ValueError(f"{text}: this is too small. Please choose a bigger area.")
        self.area = geom
        self._say(f"&#10004; {text}: about {w:.1f} x {h:.1f} km.", GREEN)

    def set_box(self, lat, lon, km=3):
        """A square area around one point."""
        if not np.isfinite([lat, lon, km]).all() or not -85 < lat < 85 or not -180 <= lon <= 180:
            raise ValueError("Use a valid latitude and longitude within the web map.")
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
        name = os.path.basename(
            files
            if isinstance(files, (str, os.PathLike))
            else next((n for n in files if n.lower().endswith(".shp")), next(iter(files)))
        )
        self._draw_area(for_map(g))  # show it also when it is too large
        x0, y0, x1, y1 = g.total_bounds
        if kind == "point":
            lo, la = geom["coordinates"][:2]
            self.lat.value, self.lon.value = round(la, 6), round(lo, 6)
            self.map.center, self.map.zoom = (la, lo), 14
            self.area, self.images, self.pick.options = None, [], []
            self._clear_images()
            self._say(
                f"&#10004; {escape(name)} is one point. Choose the size in km, then press <b>Load box</b>.",
                GREEN,
            )
            return
        self.look_at(y0, x0, y1, x1)
        self._set_area(geom, escape(name) + (" (the box around your lines or points)" if kind == "box" else ""))

    def _draw_area(self, data):
        self.draw.clear()
        self._put(
            "area",
            L.GeoJSON(
                data=data,
                style={"color": YELLOW, "fillOpacity": 0, "weight": 3},
                point_style={"radius": 5, "color": YELLOW},
                name="My area",
            ),
        )

    def _on_area_file(self):
        files = _uploaded(self.up_area)
        if files:
            self._say("Reading your file...", GREY)
            self.add_vector(files)
            if self.area and self.auto.value:
                self._find()

    def _on_draw(self, control=None, action=None, geo_json=None, **_):
        g = geo_json[0] if isinstance(geo_json, list) and geo_json else geo_json
        if action in ("created", "create") and g:

            def work():
                self._draw_area(
                    {"type": "Feature", "properties": {}, "geometry": g["geometry"]}
                )  # only one area at a time
                self._set_area(g["geometry"], "Your drawing")
                if self.auto.value:
                    self._find()
                else:
                    self.open_section("image")

            self._safe(self.go, work)()

    # ---------------- image ----------------
    def _find(self):
        self.find_images(self.d0.value, self.d1.value, self.cloud.value)

    def find_images(self, start, end, cloud=10):
        """Find Sentinel-2 images of the area between two dates, and show the clearest one."""
        if not self.area:
            raise ValueError("First choose an area: draw a box on the map.")
        self._clear_images()
        self.images, self.pick.options = [], []
        start, end = datetime.date.fromisoformat(str(start)), datetime.date.fromisoformat(str(end))
        if start > end or not 0 <= cloud <= 100:
            raise ValueError("Check the date range and choose a quality limit from 0 to 100%.")
        self._say("Checking coverage and cloud masks…", GREY)
        found = self.source.find(self.area, str(start), str(end), cloud)
        self.images = [i for i in found if i["clear"] >= 1 - cloud / 100]
        self.open_section("image")
        if not self.images:
            raise ValueError("No scenes meet the quality limit. Expand the dates or change the limit.")
        self._query = {"Start": str(start), "End inclusive": str(end), "Max excluded (%)": cloud}
        self._selecting = True
        try:
            self.pick.options = [(f"{i['date'][:10]} · {i['clear']:.0%} clear", i["id"]) for i in self.images]
            self.pick.value = self.images[0]["id"]
        finally:
            self._selecting = False
        self._on_pick()

    def _on_pick(self):
        i = next((i for i in self.images if i["id"] == self.pick.value), None)
        if not i:
            return
        self._clear_images()
        self._say("Loading the selected 10 m bands…", GREY)
        key = (i["id"], json.dumps(self.area, sort_keys=True))
        if key not in self._cache:
            lr, crs, t = self.source.fetch(i["id"], self.area)
            core.validate_grid(crs, t)
            lr = core.clip_to_area(lr, self.area, crs, t)
            if len(self._cache) >= 3:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = (lr, crs, t)
        lr, crs, t = self._cache[key]
        date = escape(str(i["date"])[:10])
        meta = self.source.describe(i["id"]) if hasattr(self.source, "describe") else {}
        info = {
            "Image": i["id"],
            "Date (UTC)": i["date"],
            "Source": getattr(self.source, "label", "Custom"),
            "Clear fraction": i["clear"],
            **self._query,
            **meta,
        }
        self._show_original(lr, crs, t, info, str(datetime.date.fromisoformat(date)), i["date"])
        self.open_section(None)
        self._say(f"Loaded {date}. Review the original or choose another scene.", GREEN)

    def use_image(self, path, *, encoding="auto"):
        """Use a local 10 m RGB-NIR GeoTIFF."""
        self._own(os.path.basename(path), path, encoding)

    def _own(self, name, data, encoding=None):
        self._clear_images()
        self._say("Reading your image…", GREY)
        encoding = encoding or self.encoding.value
        lr, crs, t = core.read_low_res(data, encoding)
        self._drop("area")
        self.draw.clear()
        self.area, self.images, self.pick.options = None, [], []
        self._own_name = name
        self._show_original(
            lr,
            crs,
            t,
            {
                "Image": name,
                "Source": "Local GeoTIFF",
                "Encoding": encoding,
                "Quality": "Cloud masking is the responsibility of the input provider",
            },
            "my_image",
            name,
        )
        self.fit_area()
        self.open_section(None)
        self._say("Check the band order and cloud mask before running.", GREEN)

    def _on_own(self):
        for name, data in _uploaded(self.up_img).items():
            self._own(name, data)

    # ---------------- run ----------------
    def run(self, uncertainty=None, *, validate=None):
        """Create a checked estimate and return its file paths."""
        if not self._now:
            raise ValueError("First draw a box or load a local GeoTIFF.")
        self.go.disabled = True
        self._drop(HIGH)
        self.files, self.audit = {}, {}
        self.view.options = [LOW, HIDE]
        self.compare(LOW)
        _show(self.save, False)
        try:
            return self._process(
                self.unc.value if uncertainty is None else uncertainty,
                self.proxy.value if validate is None else validate,
            )
        finally:
            self.go.disabled = False
            _show(self.bar, False)

    def _process(self, spread, validate):
        start = time.monotonic()
        lr, crs, t = (self._now[k] for k in ("lr", "crs", "t"))
        if self.method.value == "opensr":
            self._say("Loading the verified OpenSR model…", GREY)
        predictor, meta = resolve(self.method.value, self.model, self.seed)
        info = {**self._now["info"], **meta}
        if spread and predictor is None:
            raise ValueError("Run-to-run spread is only available for a stochastic model.")
        self.bar.value = 0
        _show(self.bar, True)

        def progress(i, n):
            self.bar.max, self.bar.value = n, i
            self._say(f"Processing {i / n:.0%} · {time.monotonic() - start:.1f} s", GREY)

        hr = core.super_resolve(lr, predictor, seed=self.seed, progress=progress)
        self._say("Checking the exported pixels…", GREY)
        folder = Path(self.folder)
        folder.mkdir(parents=True, exist_ok=True)
        d = Path(mkdtemp(prefix=self._now["stamp"] + "_", dir=folder))
        files = {
            "original": d / "original_10m.tif",
            "sharp": d / "sharp_2_5m.tif",
            "report": d / "check_report.txt",
            "picture": d / "before_after.png",
            "manifest": d / "run.json",
        }
        t4 = t * core.Affine.scale(1 / core.SCALE)
        core.save_tif(files["original"], lr, crs, t, core.NAMES, self._now["info"])
        core.save_tif(
            files["sharp"],
            hr,
            crs,
            t4,
            core.NAMES,
            {**info, "NOTE": "Estimated detail on a 2.5 m grid. Use native data for measurement."},
        )
        checks = core.check(files["original"], files["sharp"])
        text, good = core.report_text(checks, info)
        if not good:
            files["report"].write_text(text, encoding="utf-8")
            raise ValueError(f"Grid, mask or reflectance check failed. Inspect {files['report']}.")
        if spread:
            files["uncertainty"] = d / "ai_uncertainty_2_5m.tif"
            std = core.uncertainty(lr, predictor, progress=progress)
            core.save_tif(
                files["uncertainty"],
                std,
                crs,
                t4,
                ["Mean band SD, seeds 100 through 104"],
                {"NOTE": "Stochastic spread, not calibrated error. Use the estimate validity mask."},
            )
            del std
            info["Spread seeds"] = [100, 101, 102, 103, 104]
        proxy = {"status": "disabled"}
        if validate:
            self._say("Comparing reconstruction with known 10 m pixels…", GREY)
            proxy = reduced_resolution(lr, predictor, seed=self.seed)
            if proxy["status"] == "ok":
                text += "\n\n40 m → 10 m proxy test, reflectance RMSE\n"
                text += "\n".join(f"{k}   {proxy[k]['rmse']:.6f}" for k in ("nearest", "bicubic", "estimate"))
                text += f"\nEvaluated on {proxy['pixels']} pixels. This is a reduced-scale test only."
            else:
                text += "\n" + proxy["reason"]
        files["report"].write_text(text, encoding="utf-8")
        if self.area:
            files["area"] = d / "area.geojson"
            files["area"].write_text(
                json.dumps({"type": "Feature", "properties": {}, "geometry": self.area}), encoding="utf-8"
            )
        self._say("Rendering previews and packaging files…", GREY)
        core.picture(lr, hr, files["picture"], f"{self._now['title']}  ·  {meta['Method']}")
        audit = {
            "source_and_method": info,
            "checks": checks,
            "reduced_resolution": proxy,
            "transform_10m": list(t)[:6],
            "transform_2_5m": list(t4)[:6],
            "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "elapsed_seconds": round(time.monotonic() - start, 3),
        }
        files["manifest"].write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")
        z = d.with_suffix(".zip")
        with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as bundle:
            for path in files.values():
                bundle.write(path, path.name)
        self.files = {k: str(v) for k, v in dict(files, zip=z).items()}
        self.audit = audit
        box = self._overlay(HIGH, hr, crs, t4, True)
        self.view.options = [SLIDER, LOW, HIGH, HIDE]
        self.compare(SLIDER)
        _show(self.save, True)
        self.look_at(*box[0], *box[1], closer=16)
        self.open_section(None)
        stats = ""
        if proxy["status"] == "ok":
            stats = f"<br>40 → 10 m test RMSE &nbsp; {proxy['estimate']['rmse']:.5f}"
        self._say(
            f"<b>Check passed</b> · {time.monotonic() - start:.1f} s<br>Grid and mask aligned · Mean error {checks['mean_error']:.6f}"
            + stats
            + "<br>Fine detail remains unverified.",
            GREEN,
        )
        self.open_panel(False)
        return self.files

    def download(self):
        """Download in Colab or show a local Jupyter file link."""
        if not self.files:
            raise ValueError("Create an estimate before downloading.")
        try:
            from google.colab import files
        except ImportError:
            path = Path(self.files["zip"]).resolve()
            self.open_panel(True)
            if path.is_relative_to(Path.cwd()):
                href = quote(path.relative_to(Path.cwd()).as_posix())
                self._say(
                    f'<a download href="{href}" target="_blank">Save ZIP · {path.stat().st_size / 1e6:.1f} MB</a><br>{escape(str(path))}',
                    GREEN,
                )
            else:
                self._say(f"ZIP saved at {escape(str(path))}", GREEN)
        else:
            files.download(self.files["zip"])

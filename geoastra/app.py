"""The map tool. Everything is on the map: a panel that opens and closes, and a slider to compare output grids."""

import datetime, json, os, time, zipfile
from html import escape
from pathlib import Path
from tempfile import mkdtemp, TemporaryDirectory
from urllib.parse import quote
from .validation import reduced_resolution, validate_reference

import ipyleaflet as L
import ipywidgets as W
import numpy as np

from . import core, inspector, raster
from .jobs import Job
from ._version import __version__
from .event_ui import EventPanel
from .model import AI_MODES, resolve
from .sources import search_place
from .swipe import Swipe
from .vector import ACCEPT, HELP, area_of, for_map, read_vector

BLUE, RED, GREEN, GREY, ORANGE, YELLOW = "#17638A", "#C92A2A", "#007465", "#5F6B7A", "#B35900", "#FFCB57"
SLIDER, LOW, HIGH, HIDE = "Slider", "10 m", "2.5 m", "Hide"
ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/{}/MapServer/tile/{{z}}/{{y}}/{{x}}"
BASEMAPS = {
    "Topo": (
        ESRI.format("World_Topo_Map"),
        "Tiles &copy; Esri, HERE, Garmin, OpenStreetMap contributors, and the GIS User Community",
    ),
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
.geoastra { background:#fff; color:#1F2933; border-radius:6px; font-size:13px;
  --jp-widgets-color:#1F2933; --jp-widgets-label-color:#1F2933; --jp-widgets-readout-color:#1F2933; --jp-widgets-font-size:13px;
  --jp-widgets-input-color:#1F2933; --jp-widgets-input-background-color:#fff; --jp-widgets-input-border-color:#AEB7C2;
  --jp-ui-font-color0:#111; --jp-ui-font-color1:#1F2933; --jp-ui-font-color2:#4A5563; --jp-content-font-color1:#1F2933;
  --jp-layout-color0:#fff; --jp-layout-color1:#fff; --jp-layout-color2:#E9EDF2; --jp-layout-color3:#C9D1DB; --jp-border-color1:#AEB7C2; }
.geoastra input, .geoastra select { color:#1F2933 !important; background-color:#fff !important; color-scheme:light; }
.geoastra .widget-html-content, .geoastra .widget-label { color:#1F2933; line-height:1.4 !important; }
.geoastra .ss-head { background:#EAF2FB !important; color:#17638A !important; text-align:left; font-weight:600; }
.geoastra .ss-plain { background:#E9EDF2 !important; color:#1F2933 !important; }
.geoastra .ss-go { background:#007465 !important; color:#fff !important; font-weight:600; font-size:14px; }
.geoastra .ss-blue { background:#17638A !important; color:#fff !important; }
.geoastra .widget-toggle-button { background:#E9EDF2 !important; color:#1F2933 !important; }
.geoastra .widget-toggle-button.mod-active { background:#17638A !important; color:#fff !important; }
.geoastra button:disabled { opacity:.45; }
.geoastra-map .leaflet-bar a { background-color:#fff !important; color:#1F2933 !important; }
 .geoastra-map .geoastra {
  font-family: system-ui, sans-serif; border-radius: 14px; box-shadow: 0 3px 20px #0a28302b;
  border: 1px solid #d2e1e6; overflow: hidden; max-width: min(80vw,396px);
}
.geoastra-map .geoastra button {border-radius:7px;transition:background-color .13s,filter .13s;font-size:13px;}
.geoastra-map .geoastra button:hover { filter:brightness(.95); }
.geoastra-map .geoastra button:focus-visible {outline:2px solid #117da1;outline-offset:-2px}
.geoastra-map .geoastra input:not([type=checkbox]),.geoastra-map .geoastra select {
  border:1px solid #c1d2db; border-radius:6px; padding-inline:8px; min-width:0; }
.geoastra .ss-top {background:#102f41 !important;color:white !important;text-align:left;
  font-size:15px !important;font-weight:650;padding-inline:13px;letter-spacing:.15px}
.geoastra .ss-head {background:#eff5f7 !important;color:#143b4d !important;padding-left:10px}
.geoastra .ss-plain {background:#e7eff2 !important;color:#153749 !important;}
.geoastra .ss-head i,.geoastra .ss-top i {margin-right:8px}
.geoastra .ss-stat {background:#e8f6f3;border-left:3px solid #007465;padding:7px 10px;border-radius:5px;
  color:#174940;font-variant-numeric:tabular-nums;}
.geoastra .widget-html-content {white-space:normal;overflow-wrap:anywhere;}
.geoastra-map .geoastra .widget-toggle-buttons {margin:0;}
.geoastra-map .geoastra .widget-toggle-buttons button {margin:2px 1px;}
.geoastra-map .geoastra .widget-label {font-size:12px;font-weight:500;text-align:left;}
.geoastra-map .geoastra .widget-button,.geoastra-map .geoastra .widget-html,
.geoastra-map .geoastra .widget-hbox,.geoastra-map .geoastra .widget-vbox {flex-shrink:0}
.geoastra-map .leaflet-widgetcontrol:has(.geoastra) {border:0;box-shadow:none;background:transparent;}
.geoastra-map .leaflet-bar {border-radius:8px;overflow:hidden}
.geoastra-map .leaflet-container {font-family:system-ui,sans-serif;background:#dce7e9;}
.geoastra-map .leaflet-container {container-type:inline-size;}
.geoastra-map .leaflet-control .ss-icon {
  min-width:40px;color:#23363d !important;background-color:#fff !important;
  border:1px solid #15293218;border-radius:5px;box-shadow:0 1px 5px #15293236;
  padding:0 !important;background-repeat:no-repeat!important;background-position:center!important;
  background-size:21px 21px!important;font-size:0!important;
}
.geoastra-map .ss-icon:hover,.geoastra-map .ss-icon.ss-active {background-color:#dbf1ee !important;}
.geoastra-map .ss-icon:focus-visible {outline:2px solid #097c77;outline-offset:-3px;}
.geoastra-map .ss-tools {overflow:visible!important;}
.geoastra-map .ss-tools .ss-actions {margin-right:51px!important}
.geoastra-map .ss-sticky {position:sticky;top:-10px;z-index:1;background:white;gap:4px}
.geoastra-map .ss-sticky button {padding-inline:2px!important}
.geoastra-map .ss-sticky button:last-child {font-size:19px!important}
.geoastra-map .ss-readout {padding:5px 8px;background:#eaf6f4;color:#123842;border-left:3px solid #007465}
.geoastra-map .ss-plain.mod-active {background:#0a6e66!important;color:white!important}
.geoastra-map .ss-compare {position:relative}
.geoastra-map .ss-compare .widget-toggle-buttons button {padding-inline:3px}
.geoastra-map .ss-compare > .widget-html:first-child {padding-right:32px;box-sizing:border-box}
.geoastra-map .ss-mini {position:absolute;right:7px;top:5px;font-size:19px!important;padding:0}
.geoastra-map .ss-compare.ss-folded {padding:2px!important;width:42px!important;height:42px}
.geoastra-map .ss-folded > :not(.ss-mini) {display:none!important}
.geoastra-map .ss-folded .ss-mini {inset:0;margin:auto!important;height:100%!important;width:100%!important}
.geoastra-map .ss-popover select {text-overflow:ellipsis}
.geoastra-map .ss-events .widget-select option {padding:5px 6px;line-height:19px;overflow:hidden;text-overflow:ellipsis;border-radius:4px}
.geoastra-map .ss-events .widget-select option:hover {background:#e8f6f3;color:#124443}
.geoastra-map .ss-events .widget-select select {padding:2px;border-radius:6px;}
.geoastra-map .ss-events .widget-toggle-buttons button {padding-inline:2px}
.geoastra-map .ss-popover .widget-select > select {height:100%}
.geoastra-map .ss-popover {max-height:min(535px,calc(100vh - 94px))!important}
.geoastra-map .leaflet-top:has(.ss-tools) {z-index:1002}
.geoastra-map .ss-tools, .geoastra-map .leaflet-control:has(.ss-tools) {pointer-events:none}
.geoastra-map .ss-tools .ss-icon,.geoastra-map .ss-tools .ss-popover {pointer-events:auto}
.geoastra-map .ss-popover {padding:10px;max-width:min(78vw,306px);border-radius:9px;}
.geoastra-map .ss-title {font-size:15px;font-weight:700;color:#102f41;padding:4px 1px 7px;}
.geoastra-map .ss-metric {display:flex;justify-content:space-between;gap:8px;align-items:baseline;
  border-bottom:1px solid #e4ecee;padding:4px 0;font-variant-numeric:tabular-nums;font-size:12px;}
.geoastra-map .ss-metric b {color:#103b48;}
.geoastra-map .ss-note {padding:6px 0 1px;color:#475867;font-size:12px;}
.geoastra-map .geoastra .widget-upload {border-radius:6px;}
.geoastra-map .ss-popover .widget-html {width:100%;margin:2px 0;}
.geoastra-map .ss-popover .widget-hbox {max-width:100%;}
.geoastra-map .leaflet-top .leaflet-control {margin-top:12px;}
.geoastra-map .leaflet-bar {border:none;box-shadow:0 1px 6px #071c2838;border-radius:5px;}
.geoastra-map .leaflet-bar a {height:34px;width:34px;line-height:34px;}
.geoastra-map .leaflet-control-zoom a {line-height:34px;}
@container (max-width:550px) {
  .geoastra-map .ss-popover {max-width:calc(100cqw - 80px)!important;}
  .geoastra-map .leaflet-container:has(.ss-popover:not([style*="display: none"])) .ss-compare {visibility:hidden}
  .geoastra-map .ss-actions {gap:3px}
  .geoastra-map .ss-actions .ss-icon {margin-right:0!important}
  .geoastra-map .ss-compare {max-width:calc(100cqw - 22px)!important;}
}
</style>"""

# Embedded line icons keep controls legible when notebook hosts omit Font Awesome.
_ICONS = {
    "search": '<circle cx="10.5" cy="10.5" r="6.5"/><path d="m15.5 15.5 5 5"/>',
    "layers": '<path d="M12 3 2 9l10 6 10-6-10-6Zm-10 10 10 6 10-6M2 17l10 6 10-6"/>',
    "events": '<path d="M12 3 1.8 20.5h20.4L12 3Z"/><path d="M12 10v5M12 17.6v.4"/>',
    "tools": '<path d="M14 6a6 6 0 0 0-8-3l4 4-3 3-4-4a6 6 0 0 0 8 8l7 7a2 2 0 0 0 3-3l-7-7a6 6 0 0 0 0-5Z"/>',
}


def _icon(name, tip):
    button = _button(tip, "ss-icon", "", "42px", tip)
    button.layout.height = "42px"
    button.layout.margin = "0 0 0 0"
    button.add_class("ss-" + name + "-icon")
    return button


def _css_icons():
    rules = []
    for name, path in _ICONS.items():
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#25383d" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{path}</svg>'
        rules.append(
            ".geoastra-map .ss-"
            + name
            + "-icon {background-image:url('data:image/svg+xml,"
            + quote(svg, safe="")
            + "') !important;}"
        )
    return "<style>" + "".join(rules) + "</style>"


def _button(text, kind="ss-plain", icon="", width="100%", tip=""):
    b = W.Button(
        description=text,
        icon=icon,
        tooltip=tip or text,
        layout=W.Layout(width=width, height="32px", margin="2px 0"),
    )
    b.add_class(kind)
    return b


def _collapsible(box):
    """Keep a small restore button without clearing the active layers or selections."""
    button = _button("−", "ss-plain", "", "28px", "Minimize comparison controls")
    button.layout.height = "28px"
    button.add_class("ss-mini")
    box.children = (*box.children, button)

    def toggle(_):
        folded = "ss-folded" not in box._dom_classes
        (box.add_class if folded else box.remove_class)("ss-folded")
        button.description = "+" if folded else "−"
        button.tooltip = "Restore comparison controls" if folded else "Minimize comparison controls"

    button.on_click(toggle)
    return button


def _uploaded(u):
    """Uploaded files as {name: bytes}. ipywidgets 7 gives a dict, 8 gives a tuple."""
    v = u.value
    if isinstance(v, dict):
        return {k: bytes(f["content"]) for k, f in v.items()}
    return {f["name"]: bytes(f["content"]) for f in v}


def _show(widget, yes):
    widget.layout.display = "" if yes else "none"


class GeoAstra(W.VBox):
    """Everything can be done with the mouse, or with code:

    m.search("Attabad Lake")            move the map
    m.add_vector("area.shp")            use a vector file as the area
    m.set_box(36.32, 74.87, km=3)       use a square as the area
    m.find_images("2026-08-01", "2026-09-30", cloud=10)     find the images and show the clearest one, 10 m
    m.run()                             make the 2.5 m image and open the slider
    m.compare("Slider")                 "Slider", "10 m", "2.5 m" or "Hide"
    m.files                             where the results are
    """

    def __init__(
        self,
        source,
        model=None,
        center=(36.40, 74.55),
        zoom=12,
        folder="geoastra_output",
        method="cpu",
        seed=42,
    ):
        self.source, self.model, self.folder = source, model, folder
        self.seed, self._initial_method = seed, method
        self._selecting = False
        self.audit = {}
        self._bounds = None
        self._cache, self._swir_cache = {}, {}
        self._last_click = None
        self._base_selected = False
        self.area, self.images, self.files = None, [], {}
        self._found, self._searched, self._now, self._own_name = [], "", None, None
        self._layers = {}
        self.swipe = Swipe()  # the only slider of this map
        self._statuses = {}
        self._job = Job(lambda label: self._status("image", label), self._error)
        self._swir_job = Job(lambda label: self._status("swir", label), self._swir_failed)
        self._cover_job = Job(lambda label: self._status("cover", label), self._error)
        self.cover_report = None
        self._build(center, zoom)
        self.stop = _button("Stop", "ss-plain", "stop", "86px", "Stop loading or processing")
        self.stop.on_click(lambda _: self.cancel())
        self.activity = W.HTML()
        self.busy_row = W.HBox([self.stop, self.activity], layout=W.Layout(display="none", align_items="center"))
        self.busy_row.add_class("geoastra")
        super().__init__(children=[self._css, self.map, self.swipe, self.busy_row, self.log_box])
        self.add_class("geoastra-map")

    # ---------------- the screen ----------------
    def _build(self, center, zoom):
        full = W.Layout(width="100%")
        name = {"description_width": "72px"}
        self._css = W.HTML(CSS + _css_icons(), layout=W.Layout(height="0px", margin="0", overflow="hidden"))
        self.log_box = W.Output()
        default_base = "Topo" if zoom < 10 else "Satellite"
        url, credit = BASEMAPS[default_base]
        self.base = L.TileLayer(
            url=url, attribution=credit, name="Basemap", base=True, max_native_zoom=17, max_zoom=22
        )
        self.map = L.Map(
            center=center,
            zoom=zoom,
            min_zoom=2,
            zoom_control=False,
            max_zoom=22,
            layers=[self.base],
            scroll_wheel_zoom=True,
            panes={
                "ss_low": {"zIndex": 350, "pointerEvents": "none"},
                "ss_high": {"zIndex": 351, "pointerEvents": "none"},
                "ev_low": {"zIndex": 352, "pointerEvents": "none"},
                "ev_high": {"zIndex": 353, "pointerEvents": "none"},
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
            marker={"repeatMode": False},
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
        self.up_area = W.FileUpload(
            accept=ACCEPT, multiple=True, description="Upload boundary",
            layout=W.Layout(width="100%", height="32px", flex="0 0 auto"),
        )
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
            tooltip="Click the visible image to read its bands, indices and spectrum",
            layout=W.Layout(width="92px", height="32px", margin="2px 0"),
        )
        self.inspect_button.add_class("ss-plain")
        self.readout = W.HTML(layout=W.Layout(display="none", margin="2px", width="auto",
                                              max_height="min(250px,38vh)", overflow="auto"))
        self.readout.add_class("ss-readout")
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
            options=list(BASEMAPS), value=default_base, style={"button_width": "85px"}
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
            accept=".tif,.tiff", multiple=False, description="Open small GeoTIFF", layout=full
        )
        self.up_img.add_class("ss-plain")
        self.drone_path = W.Text(placeholder="Paste the local .tif path", layout=full)
        self.drone_button = _button("Preview drone GeoTIFF", "ss-blue", "image")
        self.local_status = W.HTML(layout=W.Layout(width="100%"))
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
            else [
                ("CPU · Bicubic", "cpu"),
                ("AI · Fast (3 steps)", "opensr"),
                ("AI · Detail (100 steps)", "opensr_detail"),
            ],
            value="custom" if self.model is not None else self._initial_method,
            description="Method",
            style=name,
            layout=W.Layout(width="100%"),
        )
        self.hint = W.HTML(layout=W.Layout(margin="0px 3px"))
        more = [
            self.proxy,
            self.unc,
            W.HTML(
                "<small>The 40 m to 10 m test uses your input as a reference. It cannot verify 2.5 m detail.</small>"
            ),
        ]
        upload = [
            W.HTML("<b>Drone preview</b><br><small>Paste a file path on the kernel computer. "
                   "Large RGB orthomosaics stay on disk.</small>"),
            self.drone_path,
            self.drone_button,
            self.local_status,
            W.HTML("<b>Small uploads · up to 64 MiB</b><br><small>RGB or RGBA opens a preview. For reconstruction "
                   "use 10 m red, green, blue and NIR in that order.</small>"),
            self.encoding,
            self.up_img,
            W.HTML(
                "<small>For reconstruction use a north-up grid up to 1000 × 1000 pixels and mask clouds first.</small>"
            ),
        ]
        formats = ".gpkg,.geojson,.json,.parquet,.geoparquet,.pq"
        self.training_file = W.FileUpload(accept=formats, multiple=False, description="Train · points", layout=full)
        self.validation_file = W.FileUpload(accept=formats, multiple=False, description="Validate · points", layout=full)
        self.cover_result = W.HTML(layout=W.Layout(width="100%"))
        self.reset_cover = _button("Use screening rules", "ss-plain")
        self.reset_cover.on_click(lambda _: self.reset_land_cover())
        self.training_file.observe(self._safe(self.training_file, lambda: self._cover_upload(True)), "value")
        self.validation_file.observe(self._safe(self.validation_file, lambda: self._cover_upload(False)), "value")
        cover = [W.HTML("<small>Use labelled points with a <b>class</b> field. Train on one file and "
                        "validate on a separate file. GeoPackage, GeoJSON or GeoParquet.</small>"),
                 self.training_file, self.validation_file, self.cover_result, self.reset_cover]
        self._sections = {}
        body = [
            W.HTML(
                f'<div class="ss-title">GeoAstra <small style="float:right;color:#54717e">{__version__}</small></div>'
            ),
            self.up_area,
            W.HTML(f"<small title='{HELP}'>GeoPackage · GeoJSON · GeoParquet · ZIP</small>"),
            row(self.fit, self.inspect_button, self.reset),
            self.summary,
        ]
        for key, title, inside in (
            ("area", "Area of interest", area),
            ("image", "Sentinel-2 scenes", image),
            ("upload", "Local GeoTIFF", upload),
            ("cover", "Land cover · Random Forest", cover),
            ("more", "Reconstruction checks", more),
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
        self._body.add_class("geoastra").add_class("ss-popover")
        self._body.layout.max_height = "535px"
        self.fold = _icon("tools", "GeoAstra tools and boundary upload")
        self.layer_button = _icon("layers", "Layers and opacity")
        self.search_button = _icon("search", "Search for a place or coordinates")
        self.search_form = W.VBox(
            [row(self.search_box, self.search_go), self.places],
            layout=W.Layout(width="270px", display="none", margin="0 0 0 6px"),
        )
        self.search_form.add_class("geoastra").add_class("ss-popover")
        self.search_control = W.HBox(
            [self.search_button, self.search_form],
            layout=W.Layout(align_items="flex-start", overflow="visible"),
        )
        self.boundary_toggle = W.Checkbox(value=True, description="Show boundary", indent=False, layout=full)
        self.layer_box = W.VBox(
            [
                W.HTML('<div class="ss-title">Map layers</div>'),
                self.basemap,
                self.opacity,
                self.boundary_toggle,
                W.HTML(
                    '<div class="ss-note">Opacity applies to image previews. Close disaster images to restore the basemap.</div>'
                ),
            ],
            layout=W.Layout(width="292px", display="none"),
        )
        self.layer_box.add_class("geoastra").add_class("ss-popover")
        self.layer_button.layout.margin = "0 9px 0 0"
        self.events = EventPanel(self, _button, _icon)
        self.events.button.layout.margin = "0 9px 0 0"
        self.events.button.on_click(
            lambda _: self.events.show_panel() if self.events.box.layout.display == "none" else self._pane(None)
        )
        actions = W.HBox(
            [self.events.button, self.layer_button, self.fold], layout=W.Layout(overflow="visible", margin="0 0 8px 0")
        )
        actions.add_class("ss-actions")
        self.events.minimize = _collapsible(self.events.bar)
        self.verify_button = _button(
            "Verify", "ss-go", "", "80px", "Check the exported files and compare a reference"
        )
        self.recheck = _button("Recheck saved files", "ss-plain", "refresh")
        self.reference_upload = W.FileUpload(
            accept=".tif,.tiff", multiple=False, description="Compare reference GeoTIFF", layout=full
        )
        self.reference_upload.add_class("ss-blue")
        self.reference_units = W.Dropdown(
            options=[("Metadata / reflectance", 1.0), ("Untagged DN ÷ 10,000", 0.0001)],
            value=1.0,
            description="Values",
            style=name,
            layout=full,
        )
        self.quality = W.HTML()
        self.reference_result = W.HTML()
        self.close_review = _button("Close", "ss-plain", "", "62px")
        self.review_tab = W.ToggleButtons(options=["Checks", "Reference"], style={"button_width": "129px"})
        self.check_summary = W.VBox([self.quality, self.recheck])
        self.reference_panel = W.VBox(
            [
                W.HTML(
                    '<div class="ss-note">Upload an independent 2.5 m RGB + NIR reflectance image. It must match the estimate’s CRS, extent, pixel alignment and band order.</div>'
                ),
                self.reference_units,
                self.reference_upload,
                self.reference_result,
            ],
            layout=W.Layout(display="none"),
        )
        self.review_tab.observe(self._review_tab_changed, "value")
        self.review_box = W.VBox(
            [
                row(
                    W.HTML('<div class="ss-title">Image verification</div>', layout=W.Layout(width="180px")),
                    self.close_review,
                ),
                self.review_tab,
                self.check_summary,
                self.reference_panel,
            ],
            layout=W.Layout(width="292px", display="none", max_height="535px", overflow="hidden auto"),
        )
        self.review_box.add_class("geoastra").add_class("ss-popover")
        self.panel = W.VBox(
            [actions, self._body, self.layer_box, self.events.box, self.review_box],
            layout=W.Layout(align_items="flex-end", overflow="visible"),
        )
        self.panel.add_class("ss-tools")
        self.open_section(None)
        self.open_panel(False)
        self._method_change()
        self._say("Draw a rectangle on the map to find a scene, or open a local GeoTIFF.")

        # compare, at the bottom of the map
        self.view = W.ToggleButtons(options=[LOW, HIDE], value=LOW, style={"button_width": "61px"})
        self.view_msg = W.HTML()
        self.save = _button("2.5 m ZIP", "ss-blue", "", "110px", "Download the 2.5 m estimate and report")
        _show(self.save, False)
        _show(self.verify_button, False)
        self.compare_box = W.VBox(
            [
                self.view_msg,
                self.readout,
                W.HBox([self.view, self.inspect_button], layout=W.Layout(align_items="center", flex_flow="row wrap")),
                W.HBox(
                    [self.verify_button, self.save],
                    layout=W.Layout(align_items="center", justify_content="space-between", width="100%"),
                ),
            ],
            layout=W.Layout(padding="6px 8px", display="none", max_width="min(86vw,410px)"),
        )
        self.compare_box.add_class("geoastra").add_class("ss-compare")
        self.minimize = _collapsible(self.compare_box)
        self.verify_button.layout.width = "48%"
        self.save.layout.width = "50%"

        for c in (
            L.WidgetControl(widget=self.search_control, position="topleft", transparent_bg=True),
            L.ZoomControl(position="topleft"),
            L.FullScreenControl(position="topleft"),
            self.draw,
            L.WidgetControl(widget=self.panel, position="topright", transparent_bg=True),
            L.WidgetControl(widget=self.compare_box, position="bottomleft", transparent_bg=True),
            L.ScaleControl(position="bottomright", imperial=False, max_width=105),
        ):
            self.map.add(c)

        self.search_button.on_click(lambda _: self._toggle_search())
        self.layer_button.on_click(
            lambda _: self._pane("layers" if self.layer_box.layout.display == "none" else None)
        )
        self.boundary_toggle.observe(lambda c: self._boundary_visible(c["new"]), "value")
        self.verify_button.on_click(lambda _: self._review())
        self.recheck.on_click(lambda _: self._review())
        self.close_review.on_click(lambda _: self._pane(None))
        self.reference_upload.observe(self._reference_changed, "value")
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
        self.drone_button.on_click(self._safe(
            self.drone_button, lambda: self.preview_drone(self.drone_path.value, interactive=True)
        ))
        self.go.on_click(self._safe(self.go, lambda: self.run(interactive=True)))
        self.view.observe(lambda c: c["new"] and self._look(c["new"]), "value")
        self.save.on_click(self._safe(self.save, self.download))
        self.basemap.observe(self._on_basemap, "value")

    def _say(self, text, color="#1F2933"):
        self.msg.value = (
            f"<div style='color:{color};line-height:1.45;padding:4px 2px'>{text}</div>" if text else ""
        )
        local = self._sections["upload"][1].layout.display != "none"
        self.local_status.value = self.msg.value if color == RED and local else ""

    def _status(self, key, label):
        if label:
            self._statuses[key] = label
        else:
            self._statuses.pop(key, None)
        self.activity.value = " · ".join(map(escape, self._statuses.values()))
        _show(self.busy_row, bool(self._statuses))
        if key == "image" and not label:
            _show(self.bar, False)
            self.go.disabled = False

    def _error(self, exc):
        self._say(escape(str(exc).split("?")[0][:220]), RED)
        self.open_panel(True)

    async def wait(self):
        """Wait for current map work, including follow-up image reads, without blocking widgets."""
        import asyncio

        while True:
            tasks = [self._job.task, self._cover_job.task, self._swir_job.task, self.events._job.task, self.events._refresh, self.events._drawing]
            active = [task for task in tasks if task is not None and not task.done()]
            if not active:
                if self.events._pending and not self.events._pending.cancelled():
                    await asyncio.sleep(0.05)
                    continue
                return
            await asyncio.wait(active)

    def cancel(self):
        """Stop pending map operations. Already running network reads may finish in the background."""
        self._job.cancel()
        self._cover_job.cancel()
        if self._swir_job.task:
            self._swir_job.cancel()
            self._swir_failed(None)
        self.events.cancel()
        self._say("Stopped. Choose an image or try again.", GREY)
        self.events._say("Stopped. Press Find to try again.", GREY)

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
                button.disabled = button is self.go and self._job.task is not None
                if self._job.task is None:
                    _show(self.bar, False)

        return f

    def open_panel(self, yes=True):
        """Open or close the panel on the map."""
        self._pane("tools" if yes else None)

    def _pane(self, name):
        for key, pane, button in (
            ("tools", self._body, self.fold),
            ("layers", self.layer_box, self.layer_button),
            ("events", self.events.box, self.events.button),
            ("review", self.review_box, None),
        ):
            _show(pane, key == name)
            if button is not None:
                (button.add_class if key == name else button.remove_class)("ss-active")
        if name is not None:
            self._toggle_search(False)

    def _toggle_search(self, yes=None):
        if yes is None:
            yes = self.search_form.layout.display == "none"
        if yes:
            self._pane(None)
        _show(self.search_form, yes)
        (self.search_button.add_class if yes else self.search_button.remove_class)("ss-active")

    def _boundary_visible(self, yes):
        layer = self._layers.get("area")
        if layer is not None:
            if yes and layer not in self.map.layers:
                self.map.add(layer)
            elif not yes and layer in self.map.layers:
                self.map.remove(layer)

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
                else "OpenSR DDIM · 100 steps per tile. Start with a 1 km box. First run downloads 1.13 GB. Fine features are estimates."
                if self.method.value == "opensr_detail"
                else "OpenSR · 3 steps. The first AI run downloads 1.13 GB."
                if self.method.value == "opensr"
                else "Using your supplied model"
            )
            + "</small>"
        )

    def _opacity(self, value):
        for k in (LOW, HIGH, "Drone preview"):
            if k in self._layers:
                self._layers[k].opacity = value
        self.events.opacity(value)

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

    def show(self):
        """Make this the active notebook map and display it."""
        return raster._activate(self)

    def image(self, side=None, *, point=None):
        """Get pixels on the selected grid. On sliders the default is the right side."""
        side = side.lower() if isinstance(side, str) else side
        if self.events.event or self.events._job.task or self.events._auto:
            return self.events.image(side, point=point)
        if not self._now or (side is None and self.view.value == HIDE):
            raise ValueError("Load or show an image first.")
        now = self._now
        if side is None:
            side = "right" if self.view.value in (HIGH, SLIDER) else "left"
        if side in ("right", "after", "estimate", "2.5 m"):
            if "sharp" not in self.files:
                raise ValueError("Run super-resolution first, or choose the original image.")
            with core.rasterio.open(self.files["sharp"]) as src:
                window = None
                if point is not None:
                    r, c = raster._pixel(src.crs, src.transform, point, src.shape)
                    window = raster.Window(c, r, 1, 1)
                result = raster._read(src, window)
            result.label = "2.5 m estimate"
            return result
        if side not in ("left", "before", "original", LOW, "swir"):
            raise ValueError("Choose left, right, 10 m, 2.5 m or swir.")
        data, grid, swir = now["lr"], now["t"], now.get("swir")
        if point is not None:
            r, c = raster._pixel(now["crs"], grid, point, data.shape)
            grid = grid * core.Affine.translation(c, r)
            data = data[:, r:r+1, c:c+1]
            if swir is not None:
                swir = swir[r:r+1, c:c+1]
        if side == "swir":
            if swir is None:
                raise ValueError(now.get("swir_status", "This image has no SWIR band."))
            return raster.Image(swir.copy(), now["crs"], grid, "swir", units="reflectance",
                                tags={**now["info"], "NATIVE_SPACING_M": 20, "RESAMPLING": "nearest"},
                                label="SWIR · B11 (20 m) on 10 m grid")
        data = data.copy()
        data[:, (data == 0).any(axis=0)] = np.nan
        result = raster.Image(data, now["crs"], grid, core.NAMES, units="reflectance",
                              tags=now["info"], label="10 m original")
        result._swir = swir
        result._validation = now.get("validation", {})
        result._classifier = now.get("classifier")
        return result

    def bands(self, side=None):
        return self.image(side).bands()

    def to_numpy(self, band=None, *, side=None):
        return self.image(side).to_numpy(band)

    def inspect(self, lat, lon, side=None):
        """Read one visible sample. For comparisons, analyze the underlying observation."""
        visible = self.image(side, point=(lat, lon))
        report = visible.inspect(lat, lon)
        if self._now and not self.events.event:
            if visible.label == "2.5 m estimate":
                source = self.image("original", point=(lat, lon)).inspect(lat, lon)
                for key in ("spectrum", "indices", "land_cover", "classifier", "validation", "auxiliary"):
                    report[key] = source[key]
                report["original"] = True
            report["swir_status"] = self._now.get("swir_status")
        return report

    def _cover_upload(self, training):
        widget = self.training_file if training else self.validation_file
        uploaded = _uploaded(widget)
        if not uploaded:
            return
        widget.value = ()
        operation = self.train_land_cover if training else self.validate_land_cover
        operation(next(iter(uploaded.items())), interactive=True)

    def reset_land_cover(self):
        """Forget this scene's model and validation scores."""
        self._cover_job.cancel()
        self.cover_report = None
        self.cover_result.value = ""
        if self._now:
            self._now.pop("classifier", None)
            self._now.pop("validation", None)
            self._refresh_readout()

    def train_land_cover(self, points, column="class", *, seed=42, interactive=False):
        """Fit a single-worker forest on original pixels for this scene only."""
        return self._cover_action(points, column, True, seed, interactive)

    def validate_land_cover(self, points, column="class", *, interactive=False):
        """Compare predictions to a separate set of reference points."""
        return self._cover_action(points, column, False, None, interactive)

    def _cover_action(self, points, column, training, seed, interactive):
        if not self._now or self.events.event or self.events._job.task or self.events._auto:
            raise ValueError("Load a 10 m reflectance image first.")
        if self._swir_job.task:
            raise ValueError("Wait for SWIR to load before training or validating.")
        if self._cover_job.task:
            raise ValueError("Wait for the current land-cover operation or click Stop.")
        now = self._now
        original = self.image("original")

        def work(_):
            import io
            import geopandas as gpd

            data = points
            if isinstance(data, tuple):
                name, content = data
                src = io.BytesIO(content)
            elif isinstance(data, (str, os.PathLike)):
                name = src = str(data)
            if isinstance(data, (tuple, str, os.PathLike)):
                if name.lower().endswith((".parquet", ".geoparquet", ".pq")):
                    data = gpd.read_parquet(src)
                else:
                    data = gpd.read_file(src)
            if training:
                return inspector.train(original, data, column, seed)
            return original.validate_land_cover(data, column)

        def ready(result):
            if self._now is not now:
                return
            now["validation"] = original._validation
            if training:
                now["classifier"] = original._classifier
                self.cover_report = None
                names = ", ".join(result["classes"])
                self.cover_result.value = (f'<div class="ss-stat"><b>Random Forest</b> · {result["samples"]} points'
                                            f'<br>{names}<br>Use Inspect or validate with separate points.</div>')
            else:
                self.cover_report = result
                stats = result.attrs
                counts = result.drop(columns="precision")
                rows = "".join(
                    "<tr><td>" + str(i) + "</td>" + "".join(f"<td>{int(n)}</td>" for n in row) + "</tr>"
                    for i, row in enumerate(counts.to_numpy(), 1))
                key = " · ".join(f"{i} {name}" for i, name in enumerate(counts.index, 1))
                self.cover_result.value = (
                    f'<div class="ss-stat"><b>{stats["classifier"]}</b><br>Accuracy {stats["accuracy"]:.1%}'
                    f' · {stats["samples"]} test points</div>'
                    '<details><summary>Confusion matrix</summary><small>Rows predicted · Columns reference<br>'
                    + key + '</small><table style="width:100%;text-align:center"><tr><th></th>'
                    + "".join(f"<th>{i}</th>" for i in range(1, len(counts.columns)+1))
                    + "</tr>" + rows + "</table></details>")
            self._refresh_readout()
            return result

        label = "Training Random Forest…" if training else "Checking reference points…"
        return self._cover_job.start(label, work, ready, interactive=interactive, timeout=120)

    def classify_land_cover(self):
        """Return a georeferenced class-code Image for the current 10 m scene."""
        if self._cover_job.task:
            raise ValueError("Wait for training to finish.")
        if self.events.event or not self._now:
            raise ValueError("Load and train on a Sentinel-2 scene first.")
        return inspector.classify(self.image("original"))

    def _refresh_readout(self):
        if self._last_click and self.inspect_button.value and not self.events.event:
            self._inspect(type="click", coordinates=self._last_click)

    def _reset_readout(self):
        self._last_click = None
        self.readout.value = "Click a pixel to read its bands." if self.inspect_button.value else ""

    def _inspect_state(self, enabled):
        _show(self.readout, enabled)
        self._reset_readout()
        if (enabled and not self.events.event and self._now and "swir_key" in self._now
                and "swir" not in self._now and not self._swir_job.task):
            self._load_swir(self._now["swir_key"])
        if enabled and (self._now or self.events.event):
            self._pane(None)

    def _inspect(self, **event):
        if not self.inspect_button.value or event.get("type") != "click":
            return
        self._last_click = lat, lon = event["coordinates"]
        side = None
        if self.swipe.panes:
            bounds = self.map.bounds
            if len(bounds) != 2:
                self.readout.value = "Wait for the map to settle, then click again."
                return
            west, east = bounds[0][1], bounds[1][1]
            side = "left" if lon < west + (east - west) * self.swipe.position else "right"
        try:
            if not self.opacity.value:
                raise ValueError("Increase image opacity to inspect a pixel.")
            report = inspector.render(self.inspect(lat, lon, side))
            if self._now and not self.events.event and "sharp" in self.files:
                try:
                    pair = core.detail_pair(self.files["original"], self.files["sharp"],
                                            lat, lon, self._now["look"])
                    report = (
                        '<details><summary style="cursor:pointer"><b>Full detail</b> · 10 m and 2.5 m</summary>'
                        f'<img alt="Original at left and estimate at right" src="{pair}" '
                        'style="display:block;width:100%;max-width:340px;image-rendering:pixelated">'
                        '<small>Original at left · estimate at right</small></details>'
                    ) + report
                except (OSError, ValueError, core.rasterio.errors.RasterioError):
                    # A missing file should not prevent reading the original bands.
                    pass
            self.readout.value = report
        except (ValueError, OSError, core.rasterio.errors.RasterioError) as exc:
            self.readout.value = escape(str(exc)[:180])

    def clear(self):
        """Reset layers and drawing state without deleting exports."""
        self.events.close()
        self._clear_images()
        self._cache.clear()
        self._swir_cache.clear()
        self.events._cache.clear()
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
        self._base_selected = True
        self.base.url, self.base.attribution = BASEMAPS[change["new"]]

    # ---------------- layers ----------------
    def _put(self, name, layer):
        self._drop(name)
        self._layers[name] = layer
        self.map.add(layer)

    def _drop(self, name):
        if name in (LOW, HIGH):
            self._no_slider()
        old = self._layers.pop(name, None)
        if old is not None and old in self.map.layers:
            self.map.remove(old)
            old.close()

    def _no_slider(self):
        if "ss_low" in self.swipe.panes:
            self.swipe.hide()

    def _look(self, what):
        self._reset_readout()
        low, high = self._layers.get(LOW), self._layers.get(HIGH)
        self._no_slider()
        if low is not None:
            low.visible = what in (LOW, SLIDER)
        if high is not None:
            high.visible = what in (HIGH, SLIDER)
        if what == SLIDER and low is not None and high is not None:
            self.swipe.show("ss_low", "ss_high", "Before · 10 m", "After · 2.5 m estimate")
        mode = self.audit.get("source_and_method", {}).get("Sampler", "")
        label = {"DDIM / 100 steps": "AI Detail", "DPM-Solver++ / 3 steps": "AI Fast"}.get(mode, "estimate")
        self.view_msg.value = {
            SLIDER: f"<b>Before</b> · 10 m &nbsp; | &nbsp; <b>After</b> · 2.5 m {label}",
            LOW: "<b>Before</b> · Original 10 m",
            HIGH: "<b>After</b> · Estimated 2.5 m grid",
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

    def _overlay(self, name, url, box):
        self._put(
            name,
            L.ImageOverlay(
                url=url,
                bounds=box,
                name=name,
                opacity=self.opacity.value,
                pane="ss_high" if name == HIGH else "ss_low",
            ),
        )
        return box

    def _clear_images(self):
        self._job.cancel()
        self._cover_job.cancel()
        self.cover_result.value = ""
        self.cover_report = None
        self._swir_job.cancel()
        self._drop(LOW)
        self._drop(HIGH)
        self._drop("Drone preview")
        for widget in (self.method, self.hint, self.go):
            _show(widget, True)
        self._now, self.files, self.audit, self._bounds = None, {}, {}, None
        self._reset_readout()
        _show(self.summary, False)
        _show(self.compare_box, False)
        _show(self.save, False)
        self._reset_review()

    def _show_original(self, lr, crs, t, info, stamp, title, preview=None):
        """Put the real 10 m image on the map, exactly at its place."""
        if preview is None:
            look = core.stretch_of(lr)
            preview = look, core.map_overlay(lr, crs, t, look, False)
        self._clear_images()
        self.events.close()
        self.open_panel(True)
        if not self._base_selected:
            self.basemap.value = "Satellite"
        self._now = dict(lr=lr, crs=crs, t=t, info=info, stamp=stamp, title=title, look=preview[0])
        box = self._overlay(LOW, *preview[1])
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
        limit = 22 if "Drone preview" in self._layers else 17
        self.map.zoom = max(closer, int(np.clip(np.floor(np.log2(360 / 256 / wide)), 3, limit)))

    # ---------------- search ----------------
    def search(self, place, *, interactive=False):
        """A place name, or "latitude, longitude"."""
        self._say("Searching...", GREY)
        _show(self.places, False)
        self._found = []
        return self._job.start("Finding place…", lambda _: search_place(place),
                               lambda found: self._places(place, found), interactive=interactive, timeout=36)

    def _places(self, place, found):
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
        self.search(text, interactive=True)

    def _go_to(self, p):
        name, la, lo, box = p
        self.lat.value, self.lon.value = round(la, 6), round(lo, 6)
        if box is None or max(box[2] - box[0], box[3] - box[1]) < 0.02:
            self.map.center, self.map.zoom = (la, lo), 14
        else:
            self.look_at(*box)
        self._put("place", L.Marker(location=(la, lo), draggable=False, title=name, name="Place"))
        self.open_section("area")
        if len(self._found) <= 1:
            self.open_panel(True)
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
            if isinstance(files, dict) else "GeoDataFrame"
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
        self.boundary_toggle.value = True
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
            self.open_panel(True)
            self._say("Reading your file...", GREY)
            try:
                self.add_vector(files)
                if self.area and self.auto.value:
                    self._find()
                else:
                    self.open_section("image" if self.area else "area")
            finally:
                self.up_area.value = ()

    def _on_draw(self, control=None, action=None, geo_json=None, **_):
        g = geo_json[0] if isinstance(geo_json, list) and geo_json else geo_json
        if action in ("created", "create") and g:

            def work():
                self.open_panel(True)
                if g["geometry"]["type"] == "Point":
                    lo, la = g["geometry"]["coordinates"][:2]
                    self.draw.clear()
                    self._go_to((f"{la:.5f}, {lo:.5f}", la, lo, None))
                    return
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
        self.find_images(self.d0.value, self.d1.value, self.cloud.value, interactive=True)

    def find_images(self, start, end, cloud=10, *, interactive=False):
        """Find Sentinel-2 images of the area between two dates, and show the clearest one."""
        if not self.area:
            raise ValueError("First choose an area: draw a box on the map.")
        self._clear_images()
        self.images, self.pick.options = [], []
        start, end = datetime.date.fromisoformat(str(start)), datetime.date.fromisoformat(str(end))
        if start > end or not 0 <= cloud <= 100:
            raise ValueError("Check the date range and choose a quality limit from 0 to 100%.")
        self._say("Checking coverage and cloud masks…", GREY)
        area = self.area
        self.events.close()
        return self._job.start(
            "Searching Sentinel-2…", lambda _: self.source.find(area, str(start), str(end), cloud),
            lambda found: self._found_images(found, start, end, cloud, interactive),
            interactive=interactive, timeout=120,
        )

    def _found_images(self, found, start, end, cloud, interactive):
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
        return self._on_pick(interactive=interactive)

    def _on_pick(self, interactive=True):
        i = next((i for i in self.images if i["id"] == self.pick.value), None)
        if not i:
            return
        self._clear_images()
        self._say("Loading the selected 10 m bands…", GREY)
        key = (i["id"], json.dumps(self.area, sort_keys=True))
        area, cached = self.area, self._cache.get(key)
        self.events.close()

        def fetch(_):
            if cached is None:
                lr, crs, t = self.source.fetch(i["id"], area)
                core.validate_grid(crs, t)
                lr = core.clip_to_area(lr, area, crs, t)
            else:
                lr, crs, t = cached
            meta = self.source.describe(i["id"]) if hasattr(self.source, "describe") else {}
            look = core.stretch_of(lr)
            return (lr, crs, t), meta, (look, core.map_overlay(lr, crs, t, look, False))

        return self._job.start("Loading Sentinel-2 bands…", fetch, lambda result: self._loaded(i, key, *result),
                               interactive=interactive, timeout=120)

    def _loaded(self, i, key, data, meta, preview):
        if key not in self._cache and len(self._cache) >= 3:
            oldest = next(iter(self._cache))
            self._cache.pop(oldest)
            self._swir_cache.pop(oldest, None)
        self._cache[key] = data
        lr, crs, t = data
        date = escape(str(i["date"])[:10])
        info = {
            "Image": i["id"],
            "Date (UTC)": i["date"],
            "Source": getattr(self.source, "label", "Custom"),
            "Clear fraction": i["clear"],
            **self._query,
            **meta,
        }
        self._show_original(lr, crs, t, info, str(datetime.date.fromisoformat(date)), i["date"], preview)
        self.open_section(None)
        self._say(f"Loaded {date}. Review the original or choose another scene.", GREEN)

        if callable(getattr(self.source, "fetch_swir", None)):
            self._load_swir(key)

    def _swir_failed(self, exc):
        if self._now:
            self._now["swir_status"] = "B11 unavailable · NDBI needs SWIR."
            self._refresh_readout()

    def _load_swir(self, key):
        now = self._now
        now["swir_key"] = key
        if key in self._swir_cache:
            now["swir"] = self._swir_cache[key]
            return
        now["swir_status"] = "Loading SWIR (B11)…"
        shape = now["lr"].shape[1:]

        def fetch(_):
            band = self.source.fetch_swir(key[0], now["crs"], now["t"], shape)
            if np.shape(band) != shape:
                raise ValueError("B11 does not match the scene grid.")
            band = np.ma.asarray(band, dtype="float32").filled(np.nan)
            return np.where((now["lr"] > 0).all(axis=0), band, np.nan)

        def ready(band):
            if self._now is now:
                self._swir_cache[key] = now["swir"] = band
                now.pop("swir_status", None)
                if "classifier" not in now:
                    now.pop("validation", None)
                    self.cover_report = None
                    self.cover_result.value = ""
                self._refresh_readout()

        try:
            self._swir_job.start("Loading SWIR…", fetch, ready, timeout=60)
        except Exception as exc:
            # Synchronous scripts also keep RGB-NIR if optional B11 is missing.
            self._swir_failed(exc)

    def use_image(self, path, *, encoding="auto"):
        """Use a local 10 m RGB-NIR GeoTIFF."""
        self._own(os.path.basename(path), path, encoding)

    def preview_drone(self, path, *, interactive=False):
        """Display a local RGB orthomosaic without uploading it or running OpenSR."""
        path = Path(str(path).strip().strip('"')).expanduser()
        if not path.is_file():
            raise ValueError("Paste a GeoTIFF file path on the computer running this notebook.")
        return self._own(path.name, path, drone=True, interactive=interactive)

    def _own(self, name, data, encoding=None, *, drone=False, interactive=False):
        from rasterio.enums import ColorInterp
        from .drone import preview

        auto = encoding is None
        encoding = encoding or self.encoding.value

        def prepare(_):
            with core.local_source(data) as src:
                if drone or (auto and (src.count == 3 or ColorInterp.alpha in src.colorinterp)):
                    return True, preview(src), src.shape
                lr = core._read(src, encoding)
                look = core.stretch_of(lr)
                overlay = core.map_overlay(lr, src.crs, src.transform, look, False)
                return False, (look, overlay), (lr, src.crs, src.transform)

        def publish(result):
            # Only replace the current map after decoding and projecting the new image.
            is_drone, view, content = result
            self._drop("area")
            self.draw.clear()
            self.area, self.images, self.pick.options = None, [], []
            self._own_name = name
            if is_drone:
                self.events.close()
                self._clear_images()
                self.open_panel(True)
                box = self._overlay("Drone preview", *view)
                self._bounds = (*box[0], *box[1])
                self.summary.value = (
                    f'<div class="ss-stat"><b>{escape(name[:40])}</b><br>'
                    f'{content[1]} × {content[0]} px · RGB preview only</div>'
                )
                _show(self.summary, True)
                for widget in (self.method, self.hint, self.go):
                    _show(widget, False)
                self._say("Display only. OpenSR requires 10 m Sentinel-2 RGB and NIR.", GREEN)
            else:
                info = {"Image": name, "Source": "Local GeoTIFF", "Encoding": encoding,
                        "Quality": "Cloud masking is the responsibility of the input provider"}
                self._show_original(*content, info, "my_image", name, preview=view)
                self._say("Check the band order and cloud mask before running.", GREEN)
            self.fit_area()
            self.open_section(None)

        self.local_status.value = ""
        return self._job.start("Reading local image…", prepare, publish,
                               timeout=300, interactive=interactive)

    def _on_own(self):
        if not self.up_img.value:
            return
        try:
            if self.up_img.value[0]["size"] > 64 * 1024**2:
                raise ValueError("For a large drone GeoTIFF, paste its file path in Drone preview.")
            for name, data in _uploaded(self.up_img).items():
                self._own(name, data, interactive=True)
        finally:
            self.up_img.value = ()

    # ---------------- run ----------------
    def run(self, uncertainty=None, *, validate=None, interactive=False):
        """Create a checked estimate and return its file paths."""
        if "Drone preview" in self._layers:
            raise ValueError("Drone imagery is display only. Load 10 m RGB-NIR data for OpenSR.")
        if not self._now:
            raise ValueError("First draw a box or load a local GeoTIFF.")
        self.events.close()
        self._job.cancel()
        self.go.disabled = True
        self._drop(HIGH)
        self.files, self.audit = {}, {}
        self.view.options = [LOW, HIDE]
        self.compare(LOW)
        _show(self.save, False)
        self._reset_review()
        self.bar.value = 0
        _show(self.bar, True)
        self._say("Preparing the estimate…", GREY)
        args = (self._now, self.area, self.method.value, self.model, self.seed, self.folder,
                self.unc.value if uncertainty is None else uncertainty,
                self.proxy.value if validate is None else validate)
        try:
            return self._job.start("Processing imagery…", lambda notify: self._process(notify, *args),
                                   self._finish, interactive=interactive, timeout=1800)
        finally:
            if self._job.task is None:
                self.go.disabled = False
                _show(self.bar, False)

    def _progress(self, i, n, elapsed):
        self.bar.max, self.bar.value = n, i
        self._say(f"Processing {i / n:.0%} · {elapsed:.1f} s", GREY)

    def _process(self, notify, now, area, method, model, seed, output, spread, validate):
        start = time.monotonic()
        lr, crs, t = (now[k] for k in ("lr", "crs", "t"))
        if method in AI_MODES:
            notify(self._say, "Preparing OpenSR… The first run downloads and verifies 1.13 GB.", GREY)

        def denoising(step, steps):
            if step == 1 or step % 5 == 0:
                notify(self._say, f"Refining current tile · step {step} of {steps}", GREY)

        predictor, meta = resolve(method, model, seed, denoising=denoising if method == "opensr_detail" else None)
        info = {**now["info"], **meta}
        if spread and predictor is None:
            raise ValueError("Run-to-run spread is only available for a stochastic model.")

        def progress(i, n):
            notify(self._progress, i, n, time.monotonic() - start)

        if method in AI_MODES:
            notify(self._say, f"{meta['Sampler']} per tile · {meta['Device']}. Preparing first tile…", GREY)
        hr = core.super_resolve(lr, predictor, seed=seed, progress=progress)
        notify(self._say, "Checking the exported pixels…", GREY)
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=True)
        d = Path(mkdtemp(prefix=now["stamp"] + "_", dir=folder))
        files = {
            "original": d / "original_10m.tif",
            "sharp": d / "sharp_2_5m.tif",
            "report": d / "check_report.txt",
            "picture": d / "before_after.png",
            "manifest": d / "run.json",
        }
        t4 = t * core.Affine.scale(1 / core.SCALE)
        core.save_tif(files["original"], lr, crs, t, core.NAMES, now["info"])
        core.save_tif(
            files["sharp"],
            hr,
            crs,
            t4,
            core.NAMES,
            {**info, "NOTE": "Estimated detail on a 2.5 m grid. Use native data for measurement."},
            source_means=lr,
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
            notify(self._say, "Comparing reconstruction with known 10 m pixels…", GREY)
            proxy = reduced_resolution(lr, predictor, seed=seed)
            if proxy["status"] == "ok":
                text += "\n\n40 m → 10 m proxy test, reflectance RMSE\n"
                text += "\n".join(f"{k}   {proxy[k]['rmse']:.6f}" for k in ("nearest", "bicubic", "estimate"))
                text += f"\nEvaluated on {proxy['pixels']} pixels. This is a reduced-scale test only."
            else:
                text += "\n" + proxy["reason"]
        files["report"].write_text(text, encoding="utf-8")
        if area:
            files["area"] = d / "area.geojson"
            files["area"].write_text(
                json.dumps({"type": "Feature", "properties": {}, "geometry": area}), encoding="utf-8"
            )
        notify(self._say, "Rendering previews and packaging files…", GREY)
        label = meta.get("Sampler", meta["Method"])
        core.picture(lr, hr, files["picture"], f"{now['title']}  ·  {label}")
        audit = {
            "source_and_method": info,
            "checks": checks,
            "export_sha256": {key: self._fingerprint(files[key]) for key in ("original", "sharp")},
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
        paths = {k: str(v) for k, v in dict(files, zip=z).items()}
        return paths, audit, core.map_overlay(hr, crs, t4, now["look"], True), start

    def _finish(self, result):
        self.files, self.audit, preview, start = result
        checks, proxy = self.audit["checks"], self.audit["reduced_resolution"]
        box = self._overlay(HIGH, *preview)
        self.view.options = [SLIDER, LOW, HIGH, HIDE]
        self.compare(SLIDER)
        _show(self.save, True)
        _show(self.verify_button, True)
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

    def _review_tab_changed(self, change):
        _show(self.check_summary, change["new"] == "Checks")
        _show(self.reference_panel, change["new"] == "Reference")

    def _reset_review(self):
        """Ensure no verification state is shared between images."""
        _show(self.verify_button, False)
        if self.review_box.layout.display != "none":
            self.open_panel(False)
        self.reference_upload.value = ()
        self.save.disabled = False
        self.reference_result.value = ""
        self.quality.value = ""
        self.reference_units.value = 1.0
        self.review_tab.value = "Checks"

    @staticmethod
    def _metric(label, value):
        return f'<div class="ss-metric"><span>{escape(label)}</span><b>{escape(str(value))}</b></div>'

    def _render_checks(self, c):
        passed = c["passed"]
        title = "Consistency checks passed" if passed else "Consistency checks failed"
        color = GREEN if passed else RED
        shift = c["corner_shift_m"]
        body = f'<div class="ss-stat" style="color:{color};border-color:{color}"><b>{title}</b></div>'
        method_info = self.audit["source_and_method"]
        body += self._metric("Reconstruction", method_info.get("Sampler", method_info["Method"]))
        body += self._metric("Exported files", "Unchanged" if c["unchanged"] else "Changed")
        body += self._metric("Grid alignment", "Matched" if c["grid_aligned"] else "Mismatch")
        body += self._metric("Corner shift", f"{shift:.3f} m" if shift is not None else "CRS mismatch")
        body += self._metric("Mask mismatches", f"{c['mask_mismatches']:,}")
        body += self._metric("Valid 10 m pixels", f"{c['valid_pixels']:,}")
        body += self._metric("Maximum block error", f"{c['max_error']:.7f}")
        proxy = self.audit["reduced_resolution"]
        if passed and proxy["status"] == "ok":
            body += '<div class="ss-note"><b>40 m → 10 m test</b> · reflectance RMSE</div>'
            for k, label in (
                ("nearest", "Nearest neighbour"),
                ("bicubic", "Bicubic"),
                ("estimate", "Selected method"),
            ):
                body += self._metric(label, f"{proxy[k]['rmse']:.5f}")
        body += '<div class="ss-note">Block means are constrained by design. Open Reference to test fine detail against independent imagery.</div>'
        self.quality.value = body
        self.reference_upload.disabled = not passed
        self.save.disabled = not passed

    @staticmethod
    def _fingerprint(path):
        # Detect a different export even if its 4 × 4 block means are identical.
        from hashlib import sha256

        digest = sha256()
        with open(path, "rb") as src:
            for block in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def verify(self, reference=None, *, reference_scale=1.0):
        """Recheck the two saved GeoTIFFs and optionally score a matching reference.

        A reference can be a path or GeoTIFF bytes. Its pixels are never included
        in the ZIP. A successful comparison adds a JSON report and error raster.
        """
        if not self.files:
            raise ValueError("Create a 2.5 m estimate first.")
        self._pane("review")
        self.quality.value = "Checking saved files…"
        self.reference_result.value = ""
        self.save.disabled = True
        self.reference_upload.disabled = True
        low, high = self.files["original"], self.files["sharp"]
        self.review_tab.value = "Reference" if reference is not None else "Checks"
        checks = core.check(low, high)
        checks["unchanged"] = all(
            self._fingerprint(self.files[k]) == expected for k, expected in self.audit["export_sha256"].items()
        )
        checks["passed"] = checks["passed"] and checks["unchanged"]
        if not checks["passed"]:
            self.review_tab.value = "Checks"
        self._render_checks(checks)
        if not checks["passed"] or reference is None:
            if checks["passed"] and "reference" in self.audit:
                self._show_scores(self.audit["reference"])
            return {
                "checks": checks,
                **(
                    {"reference": self.audit["reference"]}
                    if checks["passed"] and "reference" in self.audit
                    else {}
                ),
            }
        if isinstance(reference, (bytes, bytearray, memoryview)):
            name = "Uploaded GeoTIFF"
        else:
            name = Path(reference).name
        folder = Path(high).parent
        with TemporaryDirectory(dir=folder) as tmp:
            staging = Path(tmp)
            if not isinstance(reference, (str, os.PathLike)):
                ref = staging / "reference.tif"
                ref.write_bytes(reference)
            else:
                ref = Path(reference)
            error = staging / "reference_error.tif"
            scores = validate_reference(high, ref, reference_scale=reference_scale, error_map=error)
            record = {
                **scores,
                "sha256": self._fingerprint(ref),
                "source": name,
                "reference_scale": reference_scale,
                "units": "reflectance",
                "bias_convention": "estimate minus reference",
                "note": "User-supplied reference. Confirm independence, band order, dates and registration.",
            }
            audit = {**self.audit, "checks": checks, "reference": record}
            manifest = staging / "run.json"
            manifest.write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")
            bundle = staging / "updated.zip"
            with zipfile.ZipFile(bundle, "w", zipfile.ZIP_STORED) as z:
                for key, path in self.files.items():
                    if key not in ("zip", "manifest", "error_map"):
                        z.write(path, Path(path).name)
                z.write(manifest, manifest.name)
                z.write(error, error.name)
            error.replace(folder / error.name)
            manifest.replace(self.files["manifest"])
            bundle.replace(self.files["zip"])
        self.audit = audit
        self.files["error_map"] = str(folder / error.name)
        self._show_scores(record)
        return {"checks": checks, "reference": record}

    def _show_scores(self, scores):
        body = '<div class="ss-stat"><b>Reference comparison</b><br>Reflectance errors · lower is better</div>'
        body += self._metric("Common valid area", f"{scores['common_fraction']:.1%}")
        for k in ("mae", "rmse", "bias"):
            body += self._metric(k.upper(), f"{scores[k]:.6f}")
        body += '<div class="ss-note">Per-band RMSE and a spatial error map are included in the ZIP. Confirm that the reference is independent.</div>'
        self.reference_result.value = body

    def _review(self):
        try:
            self.verify()
        except (ValueError, OSError, core.rasterio.errors.RasterioError) as exc:
            self.quality.value = f'<div style="color:{RED}">Unable to verify. {escape(str(exc))}</div>'

    def _reference_changed(self, change):
        if not change["new"]:
            return
        try:
            item = change["new"][0]
            self.verify(item["content"], reference_scale=self.reference_units.value)
        except (ValueError, OSError, core.rasterio.errors.RasterioError) as exc:
            if self.save.disabled:
                self.review_tab.value = "Checks"
                self.quality.value = f'<div style="color:{RED}">Unable to verify. {escape(str(exc))}</div>'
            else:
                previous = " Previously saved results are unchanged." if "reference" in self.audit else ""
                self.reference_result.value = f'<div style="color:{RED}">{escape(str(exc))}{previous}</div>'
        finally:
            self.reference_upload.value = ()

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

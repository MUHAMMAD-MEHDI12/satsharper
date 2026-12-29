"""Georeferenced, band-first arrays shared by the notebook, Rasterio and NumPy."""

from base64 import b64encode
from contextlib import nullcontext
from html import escape
from io import BytesIO

import numpy as np
import rasterio
from rasterio.transform import rowcol
from rasterio.warp import reproject, transform, transform_bounds
from rasterio.windows import Window

from . import inspector

_MEANINGS = {
    "red": "Visible red light",
    "green": "Visible green light",
    "blue": "Visible blue light",
    "nir": "Near-infrared light, useful for vegetation",
    "b11": "Shortwave infrared light (Sentinel-2)",
    "swir": "Shortwave infrared light",
    "mndwi": "Modified normalized difference water index",
    "ibi": "Index-based built-up index",
    "bsi": "Bare soil index",
    "land_cover": "Estimated land-cover class",
    "ndbi": "Normalized difference built-up index",
    "ndvi": "Normalized difference vegetation index",
    "ndwi": "Normalized difference water index",
    "alpha": "Opacity mask",
}
_active = None


def _activate(obj):
    global _active
    _active = obj
    return obj


class Image:
    """One raster grid. Numeric data use (band, row, column) and NaN for missing samples."""

    def __init__(self, data, crs, transform, names, *, units=None, tags=None, label="Image"):
        data = np.ma.asarray(data)
        if data.ndim == 2:
            data = data[None]
        if data.ndim != 3 or not all(data.shape) or data.dtype.kind not in "fiub":
            raise ValueError("Use a real numeric array with shape (rows, columns) or (bands, rows, columns).")
        self.names = (names,) if isinstance(names, str) else tuple(names)
        if (len(self.names) != data.shape[0] or any(not isinstance(n, str) or not n.strip() for n in self.names)
                or len({n.casefold() for n in self.names}) != len(self.names)):
            raise ValueError("Give each band a different name.")
        self.units = (units,) * len(self.names) if isinstance(units, str) else tuple(units or ["value"] * len(self.names))
        if len(self.units) != len(self.names):
            raise ValueError("Give one unit per band.")
        self.crs = rasterio.crs.CRS.from_user_input(crs)
        self.transform = transform
        self.tags, self.label = dict(tags or {}), str(label)
        self.date = self.tags.get("DATE") or self.tags.get("Date (UTC)") or ""
        self._data = data.astype(np.result_type(data.dtype, np.float32), copy=False).filled(np.nan)
        self.shape = self._data.shape
        self._swir = None
        self._validation = {}
        self._classifier = None
        if np.isinf(self._data).any():
            self._data = np.where(np.isfinite(self._data), self._data, np.nan)

    def __repr__(self):
        return f"<GeoAstra.Image {self.label} {self.date} · {self.shape} · {', '.join(self.names)} · {self.crs}>"

    def _index(self, band):
        for index, name in enumerate(self.names):
            if (isinstance(band, str) and band.casefold() == name.casefold()) or band == index + 1:
                return index
        raise ValueError(f"Use a band number from 1 to {len(self.names)} or a name from {self.names}.")

    def __array__(self, dtype=None, copy=None):
        if copy is False and dtype is not None and np.dtype(dtype) != self._data.dtype:
            raise ValueError("A dtype conversion requires a copy.")
        a = self._data.astype(dtype, copy=False) if dtype is not None else self._data
        return a.copy() if copy else a

    def to_numpy(self, band=None):
        """Return a writable copy. A band name or 1-based number selects a 2D array."""
        return (self._data if band is None else self._data[self._index(band)]).copy()

    def bands(self):
        """Summarize finite samples in a pandas table, in the image's own units."""
        import pandas as pd

        rows = []
        for name, unit, a in zip(self.names, self.units, self._data):
            valid = a[np.isfinite(a)]
            rows.append(dict(band=name, meaning=_MEANINGS.get(name.lower(), name), unit=unit,
                             valid=valid.size, min=float(valid.min()) if valid.size else np.nan,
                             mean=float(valid.mean(dtype="float64")) if valid.size else np.nan,
                             max=float(valid.max()) if valid.size else np.nan, date=self.date, source=self.label))
        return pd.DataFrame(rows)

    def sample(self, lat, lon):
        """Read a pixel at latitude, longitude in degrees. Outside the image returns NaN."""
        try:
            r, c = _pixel(self.crs, self.transform, (lat, lon), self.shape)
        except ValueError:
            return dict.fromkeys(self.names, np.nan)
        return {name: float(a[r, c]) for name, a in zip(self.names, self._data)}

    def inspect(self, lat, lon):
        """Return pixel values, reflectance indices, spectrum and a possible land-cover class."""
        try:
            r, c = _pixel(self.crs, self.transform, (lat, lon), self.shape)
        except ValueError:
            r = c = None
        values = {name: float(a[r, c]) if r is not None else np.nan
                  for name, a in zip(self.names, self._data)}
        report = inspector.describe(self, r, c)
        return dict(values=values, units=self.units, lat=lat, lon=lon, label=self.label,
                    date=self.date, auxiliary=self._swir is not None and "swir" in report["spectrum"],
                    **report)

    def validate_land_cover(self, points, column="class"):
        """Check class precision against independent reference points in a GeoDataFrame."""
        return inspector.validate(self, points, column)

    def sample_points(self, points):
        """Append band columns to a copy of a GeoDataFrame of points, keeping its CRS and index."""
        if points.crs is None or not (points.geom_type == "Point").all() or points.is_empty.any():
            raise ValueError("Use a GeoDataFrame of nonempty points with a CRS.")
        if set(points.columns).intersection(self.names):
            raise ValueError("Rename existing columns that match the image bands first.")
        out = points.copy()
        xy = points.geometry.to_crs(self.crs)
        r, c = rowcol(self.transform, xy.x.to_numpy(), xy.y.to_numpy())
        valid = (r >= 0) & (r < self.shape[1]) & (c >= 0) & (c < self.shape[2])
        for name, a in zip(self.names, self._data):
            values = np.full(len(out), np.nan)
            values[valid] = a[r[valid], c[valid]]
            out[name] = values
        return out

    def with_data(self, data, names, *, units="value"):
        """Keep this grid and source metadata for an array computed with NumPy."""
        if np.shape(data)[-2:] != self.shape[-2:]:
            raise ValueError("The new array must have the same rows and columns as the image.")
        return Image(data, self.crs, self.transform, names, units=units,
                     tags={**self.tags, "DERIVED_FROM": self.label}, label="Computed image")

    def to_geotiff(self, path):
        """Write numeric values, names, units, metadata and the grid to a GeoTIFF."""
        count, h, w = self.shape
        with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=count,
                           crs=self.crs, transform=self.transform, dtype=self._data.dtype,
                           nodata=np.nan, compress="deflate", tiled=True) as dst:
            dst.write(self._data)
            dst.descriptions = self.names
            dst.units = self.units
            dst.update_tags(**{**self.tags, "GEOASTRA_LABEL": self.label})
        return path

    def _overlay(self, band, name):
        from PIL import Image as PILImage
        from ipyleaflet import ImageOverlay

        _, h, w = self.shape
        extent = rasterio.transform.array_bounds(h, w, self.transform)
        bounds = transform_bounds(self.crs, "EPSG:3857", *extent)
        scale = min(1, 1400 / max(h, w))
        h, w = max(1, round(h * scale)), max(1, round(w * scale))
        grid = rasterio.transform.from_bounds(*bounds, w, h)
        lookup = {n.lower(): i for i, n in enumerate(self.names)}
        rgb = ("red", "green", "blue")
        if band is not None or self.shape[0] < 3:
            indexes = [self._index(band) if band is not None else 0]
        else:
            indexes = [lookup[n] for n in rgb] if all(n in lookup for n in rgb) else range(3)
        pixels = np.zeros((h, w, 4), dtype="uint8")
        valid = np.ones((h, w), dtype=bool)
        for j, i in enumerate(indexes):
            a = np.empty((h, w), dtype=self._data.dtype)
            reproject(self._data[i], a, src_crs=self.crs, src_transform=self.transform,
                      dst_crs="EPSG:3857", dst_transform=grid, src_nodata=np.nan, dst_nodata=np.nan)
            good = np.isfinite(a)
            valid &= good
            if good.any():
                lo, hi = (0, 255) if self.units[i] == "RGB level" else np.percentile(a[good], (2, 98))
                pixels[:, :, j][good] = np.clip((a[good] - lo) * 255 / (hi - lo), 0, 255) if hi > lo else 128
        if self.names == ("land_cover",) and self.units == ("class code",):
            colors = np.asarray(inspector.COLORS, dtype="uint8")
            valid &= (a >= 1) & (a <= len(colors)) & (a == np.floor(a))
            pixels[valid, :3] = colors[a[valid].astype(int) - 1]
        elif len(indexes) == 1:
            pixels[:, :, 1:3] = pixels[:, :, :1]
        pixels[:, :, 3] = valid * 255
        buf = BytesIO()
        PILImage.fromarray(pixels).save(buf, "PNG", compress_level=2)
        west, south, east, north = transform_bounds("EPSG:3857", "EPSG:4326", *bounds)
        url = "data:image/png;base64," + b64encode(buf.getvalue()).decode("ascii")
        return ImageOverlay(url=url, bounds=((south, west), (north, east)), name=name,
                            attribution=escape(str(self.tags.get("CREDIT", ""))))

    def add_to(self, target, *, band=None, name=None, zoom=True):
        """Add an overlay to an ipyleaflet, geemap or leafmap widget. No Earth Engine upload."""
        import ipyleaflet as L

        if not isinstance(target, L.Map):
            raise TypeError("Use an ipyleaflet map or the ipyleaflet backend of geemap or leafmap.")
        label = name or (self.names[self._index(band)] if band is not None else self.label)
        layer = self._overlay(band, label)
        L.Map.add(target, layer)
        if zoom:
            (s, w), (n, e) = layer.bounds
            target.center = ((s + n) / 2, (w + e) / 2)
            span = max((e - w) / 720, (n - s) / (460 * max(0.01, np.cos(np.radians(target.center[0])))))
            target.zoom = int(np.clip(np.floor(np.log2(360 / (256 * max(span, 1e-10)))), 1, 20))
        return layer

    def show(self, *, band=None):
        """Display an interactive map. Click for numeric values before display stretching."""
        import ipyleaflet as L
        import ipywidgets as W

        m = L.Map(layout=W.Layout(height="540px", width="100%"), max_zoom=22)
        layer = self.add_to(m, band=band)
        readout = W.HTML(layout=W.Layout(padding="6px 10px", max_width="min(80vw,400px)",
                                         max_height="245px", overflow="auto"))
        readout.value = f"<b>{escape(layer.name)}</b> · Click the image to inspect its bands."
        if self.names == ("land_cover",) and self.units == ("class code",):
            legend = W.HTML(" ".join(
                f'<span style="color:rgb{color}">■</span> {label}'
                for label, color in zip(inspector.CLASSES, inspector.COLORS)))
            m.add(L.WidgetControl(widget=legend, position="topright"))
        m.add(L.WidgetControl(widget=readout, position="bottomleft"))

        def inspect(**event):
            if event.get("type") == "click":
                readout.value = self._readout(*event["coordinates"])

        m.on_interaction(inspect)
        _activate(self)
        return m

    def _readout(self, lat, lon):
        if self.names == ("land_cover",) and self.units == ("class code",):
            code = self.sample(lat, lon)["land_cover"]
            if code in range(1, len(inspector.CLASSES) + 1):
                return f'<b>{inspector.CLASSES[int(code)-1]}</b> · Random Forest · {lat:.6f}, {lon:.6f}'
            return "No valid pixel here."
        return inspector.render(self.inspect(lat, lon))


def _pixel(crs, grid, point, shape):
    lat, lon = point
    x, y = transform("EPSG:4326", crs, [lon], [lat])
    r, c = rowcol(grid, x[0], y[0])
    if not (0 <= r < shape[-2] and 0 <= c < shape[-1]):
        raise ValueError("No valid pixel here.")
    return int(r), int(c)


def _read(src, window=None):
    if not src.crs:
        raise ValueError("The raster needs a coordinate reference system (CRS).")
    if window is None:
        window = Window(0, 0, src.width, src.height)
    window = window.intersection(Window(0, 0, src.width, src.height))
    if any(int(x) != x for x in window.flatten()):
        raise ValueError("Use an integer Rasterio window.")
    if src.count * window.width * window.height > 64_000_000:
        raise ValueError("This image is large. Choose a smaller area with window=rasterio.windows.Window(...).")
    if any(np.dtype(t).kind == "c" for t in src.dtypes):
        raise ValueError("Convert complex bands to a real measurement before display.")
    dt = np.result_type(*src.dtypes, np.float32)
    a = src.read(masked=True, window=window, out_dtype=dt).filled(np.nan)
    for b, scale, offset in zip(a, src.scales, src.offsets):
        b *= scale
        b += offset
    names, used = [], set()
    for i, desc in enumerate(src.descriptions):
        color = src.colorinterp[i].name
        name = desc or (color if color in ("red", "green", "blue", "alpha") else f"band_{i + 1}")
        while name.casefold() in used:
            name += f"_{i + 1}"
        used.add(name.casefold())
        names.append(name)
    tags = src.tags()
    default = "RGB level" if "Maxar" in tags.get("CREDIT", "") else "value"
    label = tags.get("GEOASTRA_LABEL") or tags.get("SCENE") or "Raster"
    if label == "Raster" and tags.get("NOTE", "").startswith("Estimated"):
        label = "Estimated grid"
    return Image(a, src.crs, src.window_transform(window), names,
                 units=[u or default for u in src.units], tags=tags, label=label)


def open_image(source, *, window=None):
    """Open a GeoTIFF path or a Rasterio dataset. Apply its masks, scales and offsets once."""
    with (nullcontext(source) if hasattr(source, "read") else rasterio.open(source)) as src:
        return _activate(_read(src, window))


def image(source=None, *, side=None):
    """Get the active image or one side ('left' or 'right') of a GeoAstra map."""
    obj = _active if source is None else source
    if obj is None:
        raise ValueError("Open a GeoTIFF with GeoAstra.open_image(path) or load an image on GeoAstra.Map().")
    if hasattr(obj, "image"):
        return obj.image(side=side)
    if side is not None:
        raise ValueError("Choose a side only on a comparison map.")
    return obj if isinstance(obj, Image) else open_image(obj)


def show(source=None, *, band=None, side=None):
    """Show a path, dataset, Image or map. With no arguments, redisplay the active view."""
    obj = _active if source is None else source
    if obj is None:
        from . import Map
        return Map()
    if hasattr(obj, "image") and band is None and side is None:
        return obj.show()
    return image(obj, side=side).show(band=band)


def bands(source=None, *, side=None):
    """Return the current image's pandas band summary."""
    return image(source, side=side).bands()


def to_numpy(band=None, *, side=None):
    """Copy numeric pixels from the active image, optionally selecting one band."""
    return image(side=side).to_numpy(band)

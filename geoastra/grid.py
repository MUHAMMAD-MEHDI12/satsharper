"""Copy a 10 m raster to a 1 m grid without inferring subpixel measurements."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np
import rasterio
from rasterio.enums import MaskFlags
from rasterio.io import MemoryFile
from rasterio.transform import Affine
from rasterio.windows import Window

from .core import MAX_KM, validate_grid
from .jobs import checkpoint
from .raster import Image

# GDAL's block cache is process-wide. Prevent overlapping exports from
# restoring a stale limit when their contexts exit out of order.
_CACHE_LOCK = Lock()


@contextmanager
def _limited_cache():
    with _CACHE_LOCK:
        checkpoint()
        previous = rasterio.env.get_gdal_config("GDAL_CACHEMAX")
        with rasterio.Env(GDAL_CACHEMAX=min(previous, 32 * 1024**2), GDAL_TIFF_INTERNAL_MASK=True):
            yield


_FACTOR = 10
_TILE = 32
_LABEL = "1 m grid · repeated 10 m measurements"
_TAGS = {
    "GEOASTRA_LABEL": _LABEL,
    "GEOASTRA_GRID_SPACING_M": "1",
    "GEOASTRA_SOURCE_SPACING_M": "10",
    "GEOASTRA_RESAMPLING": "nearest",
    "GEOASTRA_NOTE": "Each 10 m source cell is copied to 100 cells. No additional spatial detail.",
}


def _outlines(crs, t, shape, bounds):
    """Project only the visible grid lines, with a small pan margin. Never expand the raster."""
    from rasterio.warp import transform, transform_bounds

    (south, west), (north, east) = bounds
    left, bottom, right, top = transform_bounds("EPSG:4326", crs, west, south, east, north)
    # The exporter requires a north-up, 10 m source.
    c0, r0 = (left - t.c) / t.a, (top - t.f) / t.e
    c1, r1 = (right - t.c) / t.a, (bottom - t.f) / t.e
    x0, y0 = max(0, int(np.floor(c0)) - 2), max(0, int(np.floor(r0)) - 2)
    x1, y1 = min(shape[1], int(np.ceil(c1)) + 2), min(shape[0], int(np.ceil(r1)) + 2)
    if x0 >= x1 or y0 >= y1 or (x1 - x0 + y1 - y0) * _FACTOR > 1000:
        # A zoom or pan can briefly supply the old, wider viewport.
        return [], []

    def lines(n):
        xs = t.c + t.a * np.arange(x0 * n, x1 * n + 1) / n
        ys = t.f + t.e * np.arange(y0 * n, y1 * n + 1) / n
        x = np.r_[np.repeat(xs, 2), np.tile(xs[[0, -1]], len(ys))]
        y = np.r_[np.tile(ys[[0, -1]], len(xs)), np.repeat(ys, 2)]
        lon, lat = transform(crs, "EPSG:4326", x, y)
        points = list(zip(lat, lon))
        return [points[i:i+2] for i in range(0, len(points), 2)]

    return lines(1), lines(_FACTOR)


@contextmanager
def _source(source):
    if isinstance(source, Image):
        with MemoryFile() as mem:
            source.to_geotiff(mem.name)
            with mem.open() as src:
                yield src
    elif hasattr(source, "read_masks"):
        yield source
    else:
        with rasterio.open(source) as src:
            yield src


def _validate(src):
    validate_grid(src.crs, src.transform)
    if max(src.width, src.height) > MAX_KM * 100:
        raise ValueError("Crop to at most 1000 × 1000 source pixels. The new grid has 100 times as many cells.")
    if len(set(src.dtypes)) != 1 or np.dtype(src.dtypes[0]).kind not in "fiu":
        raise ValueError("Use real numeric bands of the same data type.")
    if src.gcps[0] or src.rpcs:
        raise ValueError("Use an affine, georeferenced raster without additional ground control points or RPCs.")


def _windows(src):
    """Pair each small source window with a tile in the enlarged GeoTIFF."""
    for y in range(0, src.height, _TILE):
        for x in range(0, src.width, _TILE):
            checkpoint()
            w, h = min(_TILE, src.width - x), min(_TILE, src.height - y)
            yield Window(x, y, w, h), Window(x * _FACTOR, y * _FACTOR, w * _FACTOR, h * _FACTOR)


def _tags(tags):
    # Source statistics can include counts that no longer apply on a denser grid.
    return {k: v for k, v in tags.items() if not k.startswith("STATISTICS_")}


def _write(src, path):
    options = dict(
        driver="GTiff", count=src.count, dtype=src.dtypes[0], crs=src.crs, nodata=src.nodata,
        width=src.width * _FACTOR, height=src.height * _FACTOR,
        transform=src.transform * Affine.scale(1 / _FACTOR),
        tiled=True, blockxsize=_TILE * _FACTOR, blockysize=_TILE * _FACTOR,
        compress="deflate", zlevel=1, bigtiff="IF_SAFER",
    )
    # NoData masks are derived from the copied values. Keep explicit masks even
    # when they mark a pixel equal to the NoData value as valid.
    shared_mask = any(MaskFlags.per_dataset in flags and MaskFlags.alpha not in flags
                      for flags in src.mask_flag_enums)
    with rasterio.open(path, "w", **options) as dst:
        dst.descriptions, dst.units = src.descriptions, src.units
        dst.scales, dst.offsets = src.scales, src.offsets
        dst.colorinterp = src.colorinterp
        dst.update_tags(**{**_tags(src.tags()), **_TAGS})
        for band in src.indexes:
            dst.update_tags(band, **_tags(src.tags(band)))
            if src.colorinterp[band - 1] == rasterio.enums.ColorInterp.palette:
                dst.write_colormap(band, src.colormap(band))
        for small, large in _windows(src):
            data = src.read(window=small)
            dst.write(data.repeat(_FACTOR, 1).repeat(_FACTOR, 2), window=large)
            if shared_mask:
                mask = src.dataset_mask(window=small)
                dst.write_mask(mask.repeat(_FACTOR, 0).repeat(_FACTOR, 1), window=large)


def _mismatches(original, expanded):
    # Compare *each* cell independently, including the stored values under a mask.
    bands, rows, cols = original.shape
    blocks = expanded.reshape(bands, rows, _FACTOR, cols, _FACTOR)
    source = original[:, :, None, :, None]
    different = blocks != source
    if source.dtype.kind == "f":
        different &= ~(np.isnan(source) & np.isnan(blocks))
    return int(np.count_nonzero(different))


def _check(src, dst):
    grid = (
        dst.count == src.count and dst.crs == src.crs
        and dst.width == src.width * _FACTOR and dst.height == src.height * _FACTOR
        and np.allclose(dst.transform[:6], (src.transform * Affine.scale(1 / _FACTOR))[:6],
                        atol=1e-9, rtol=0)
        and np.allclose(dst.bounds, src.bounds, atol=1e-7, rtol=0)
    )
    metadata = (
        dst.dtypes == src.dtypes and dst.descriptions == src.descriptions
        and dst.units == src.units and dst.colorinterp == src.colorinterp
        and dst.scales == src.scales and dst.offsets == src.offsets
        and all(a == b or (a is not None and b is not None and np.isnan(a) and np.isnan(b))
                for a, b in zip(src.nodatavals, dst.nodatavals))
        and all(dst.tags().get(k) == v for k, v in _TAGS.items())
    )
    report = dict(passed=False, grid_match=bool(grid), metadata_match=bool(metadata),
                  value_mismatches=None, mask_mismatches=None, source_pixels=src.width * src.height,
                  grid_pixels=dst.width * dst.height, bands=src.count, source_spacing_m=10, grid_spacing_m=1)
    if not grid or dst.dtypes != src.dtypes:
        return report
    values = masks = 0
    for small, large in _windows(src):
        values += _mismatches(src.read(window=small), dst.read(window=large))
        masks += _mismatches(src.read_masks(window=small), dst.read_masks(window=large))
    report.update(value_mismatches=values, mask_mismatches=masks,
                  passed=bool(metadata and values == masks == 0))
    return report


def verify_1m(source, output):
    """Recheck all saved samples, band masks and georeferencing against a 10 m source."""
    with _limited_cache(), _source(source) as src, rasterio.open(output) as dst:
        _validate(src)
        return _check(src, dst)


def _export(source, output):
    target = Path(output)
    if target.suffix.lower() not in (".tif", ".tiff"):
        raise ValueError("Choose a GeoTIFF path ending in .tif or .tiff.")

    def protect():
        for suffix in ("", ".msk", ".aux.xml", ".ovr"):
            if Path(str(target) + suffix).exists():
                raise FileExistsError(f"Choose a new file name. {target} or a related file already exists.")

    protect()
    with _limited_cache(), _source(source) as src:
        _validate(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp) / "grid.tif"
            _write(src, stage)
            with rasterio.open(stage) as saved:
                report = _check(src, saved)
                if len(saved.files) != 1 or not report["passed"]:
                    raise ValueError(f"Cannot preserve this raster in one verified GeoTIFF. {report}")
            checkpoint()
            protect()
            stage.replace(target)
    return str(target), report


def export_1m(source, output=None):
    """Copy original 10 m values to a verified 1 m grid. The effective resolution stays 10 m.

    Supply a GeoTIFF path, an open Rasterio dataset or a GeoAstra Image. Direct
    file input keeps raw samples, masks, units, scales and offsets without calibration.
    """
    if output is None:
        if isinstance(source, Image) or hasattr(source, "read_masks"):
            raise ValueError("Supply output='grid_1m.tif' for an in-memory image or open dataset.")
        path = Path(source)
        output = path.with_name(path.stem + "_grid_1m.tif")
    return _export(source, output)[0]

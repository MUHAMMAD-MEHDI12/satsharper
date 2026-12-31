"""Small, display-only Web Mercator previews of georeferenced RGB orthomosaics."""

import base64
from io import BytesIO

import numpy as np
from PIL import Image
from rasterio.enums import ColorInterp, Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds


def preview(src, limit=1536):
    """Return a bounded map overlay. Never read a full-resolution mosaic into Python."""
    if src.driver != "GTiff" or not src.crs or src.transform.is_identity or src.transform.is_degenerate:
        raise ValueError("Open an orthomosaic GeoTIFF with a coordinate system and a valid transform.")
    colors = src.colorinterp
    rgb = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
    if all(c in colors for c in rgb):
        bands = [colors.index(c) + 1 for c in rgb]
    elif src.count >= 3 and not set(colors[:3]).intersection((*rgb, ColorInterp.alpha, ColorInterp.palette)):
        bands = [1, 2, 3]
    else:
        raise ValueError("Drone preview needs three RGB bands. Export a true-colour orthomosaic.")
    west, south, east, north = transform_bounds(src.crs, 4326, *src.bounds, densify_pts=21)
    if not (-180 <= west < east <= 180 and -85.0511 <= south < north <= 85.0511):
        raise ValueError("This image falls outside the map. Check its coordinate system and bounds.")
    xy = transform_bounds(4326, 3857, west, south, east, north)
    dx, dy = xy[2] - xy[0], xy[3] - xy[1]
    step = max(dx, dy) / min(limit, max(src.shape))
    width, height = max(1, round(dx / step)), max(1, round(dy / step))
    # A virtual target grid bounds memory even when the source is a multi-GB TIFF.
    with WarpedVRT(src, crs=3857, transform=from_bounds(*xy, width, height),
                   width=width, height=height, resampling=Resampling.bilinear,
                   add_alpha=ColorInterp.alpha not in colors, warp_mem_limit=64) as vrt:
        pixels = vrt.read(bands)
        alpha = vrt.read(vrt.colorinterp.index(ColorInterp.alpha) + 1)
    good = (alpha > 0) & np.isfinite(pixels).all(axis=0)
    if not good.any():
        raise ValueError("No visible RGB pixels. Check the GeoTIFF's alpha, NoData and coordinate system.")
    rgba = np.zeros((4, height, width), dtype="uint8")
    if pixels.dtype == np.uint8:
        rgba[:3] = pixels
        rgba[3, good] = alpha[good]
    else:
        # One stretch across all channels preserves relative colour in 16-bit images.
        lo, hi = np.percentile(pixels[:, good], (1, 99))
        if hi <= lo:
            lo, hi = min(0, lo), max(1, hi)
        for out, band in zip(rgba, pixels):
            out[good] = np.clip((band[good].astype("float32") - lo) * (255 / (hi - lo)), 0, 255)
        rgba[3, good] = 255
    stream = BytesIO()
    Image.fromarray(rgba.transpose(1, 2, 0)).save(stream, "WEBP", quality=90, method=2)
    url = "data:image/webp;base64," + base64.b64encode(stream.getvalue()).decode()
    return url, ((south, west), (north, east))

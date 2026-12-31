"""The image work: read, sharpen, keep the measured values, save and check. No screen code here."""

import base64, io
from contextlib import contextmanager, ExitStack
import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import Affine
from rasterio.warp import transform_bounds

from .engine import SCALE, block_mean, keep_measured_values, super_resolve, uncertainty

__all__ = ["SCALE", "block_mean", "keep_measured_values", "super_resolve", "uncertainty"]
MAX_KM = 10  # largest side of the area
NAMES = ["red", "green", "blue", "nir"]


# ---------------- area ----------------
def bounds_of(geom):
    pts = []

    def walk(c):
        if isinstance(c[0], (int, float)):
            pts.append(c[:2])
        else:
            for k in c:
                walk(k)

    walk(geom["coordinates"])
    a = np.array(pts, float)
    return a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()


def make_grid(geom, crs, transform):
    """A box around the area that sits exactly on the satellite's own pixels."""
    t = Affine(*transform[:6])
    validate_grid(crs, t)
    left, bottom, right, top = transform_bounds("EPSG:4326", crs, *bounds_of(geom), densify_pts=21)
    size = t.a
    c0, c1 = np.floor((left - t.c) / size), np.ceil((right - t.c) / size)
    r0, r1 = np.floor((t.f - top) / size), np.ceil((t.f - bottom) / size)
    w, h = int(c1 - c0), int(r1 - r0)
    if max(w, h) * size > MAX_KM * 1000:
        raise ValueError(
            f"The area is {w * size / 1000:.1f} x {h * size / 1000:.1f} km. Please keep each side under {MAX_KM} km."
        )
    if min(w, h) < 8:
        raise ValueError("The area is too small. Please draw a bigger box.")
    return w, h, Affine(size, 0, t.c + c0 * size, 0, -size, t.f - r0 * size)


# ---------------- low-resolution image ----------------


def validate_grid(crs, t: Affine, *, local=False) -> None:
    """Check both axes and actual linear units before using metre-based limits."""
    if crs is None:
        raise ValueError("Missing coordinate system. Re-export with a projected CRS.")
    crs = rasterio.crs.CRS.from_user_input(crs)
    if not crs.is_projected or not np.isclose(crs.linear_units_factor[1], 1):
        raise ValueError("Use a projected coordinate system in metres, for example local UTM.")
    # Some cropped/reprojected GeoTIFFs have sub-millimetre rounding per
    # pixel. Preserve their actual transform. Remote grid creation stays strict.
    tol = 0.001 if local else 1e-6
    if (not np.isfinite(t[:6]).all() or abs(t.b) > 1e-6 or abs(t.d) > 1e-6
            or abs(t.a - 10) > tol or abs(t.e + 10) > tol):
        raise ValueError("A north-up 10 m × 10 m grid is required. Check the pixel size and rotation.")


def _read(src, encoding: str = "auto") -> np.ndarray:
    validate_grid(src.crs, src.transform, local=True)
    if src.count != 4 or rasterio.enums.ColorInterp.alpha in src.colorinterp:
        raise ValueError("Select exactly red, green, blue and NIR (B04, B03, B02, B08), without alpha.")
    if max(src.shape) > MAX_KM * 100:
        raise ValueError("Crop the input to at most 1000 × 1000 pixels before loading.")
    aliases = (("red", "b4", "b04"), ("green", "b3", "b03"), ("blue", "b2", "b02"), ("nir", "b8", "b08"))
    for i, name in enumerate(src.descriptions):
        if name and name.strip():
            label = name.strip().lower().split()[0]
            if (label in NAMES or (label.startswith("b") and label[1:].isdigit())) and label not in aliases[i]:
                raise ValueError("Unexpected band order. Export B04, B03, B02, B08 in that order.")
    if encoding not in ("auto", "reflectance", "scaled", "offset"):
        raise ValueError("Choose auto, reflectance, scaled or offset for the input encoding.")
    raw = src.read(masked=True).astype("float32")
    data = raw.filled(0)
    invalid = np.ma.getmaskarray(raw).any(axis=0) | ~np.isfinite(data).all(axis=0)
    scales = np.array(src.scales, dtype="float32")[:, None, None]
    offsets = np.array(src.offsets, dtype="float32")[:, None, None]
    if encoding == "auto" and ((scales != 1).any() or offsets.any()):
        data = data * scales + offsets
    elif encoding in ("offset", "scaled") or (encoding == "auto" and np.issubdtype(src.dtypes[0], np.integer)):
        data = (data - (1000 if encoding == "offset" else 0)) / 10000
    invalid |= (data <= 0.00005).any(axis=0)
    data[:, invalid] = 0
    if invalid.all():
        raise ValueError("The image has no usable pixels. Check the area, mask and encoding.")
    if not np.isfinite(data).all() or data.max() > 6.5535:
        raise ValueError("Values exceed the supported range. Check the reflectance encoding and scale.")
    return data


@contextmanager
def local_source(data):
    """Open a notebook upload or a file path for the duration of the read."""
    with ExitStack() as stack:
        if isinstance(data, bytes):
            mem = stack.enter_context(MemoryFile(data))
            src = stack.enter_context(mem.open())
        else:
            src = stack.enter_context(rasterio.open(data))
        yield src


def read_low_res(data, encoding: str = "auto"):
    """Read a path or GeoTIFF bytes. Auto uses explicit metadata, then dtype."""
    with local_source(data) as src:
        return _read(src, encoding), src.crs, src.transform


def clip_to_area(array, geom, crs, t):
    """Keep centres within a WGS84 polygon, excluding its holes."""
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom

    outside = geometry_mask([transform_geom("EPSG:4326", crs, geom)], out_shape=array.shape[-2:], transform=t)
    result = array.copy()
    result[:, outside] = 0
    if not result.any():
        raise ValueError("No valid pixels inside this boundary. Adjust the area or date.")
    return result


def _encode_blocks(part, low):
    """Round to uint16 while preserving each band's source sum.

    For a 10 m input on the 1/10000 scale, the 16 saved values sum to exactly
    16 times the source DN. For other scales choose the nearest feasible sum.
    Distribute unit increments to the largest fractional remainders first.
    """
    b, h, w = low.shape
    blocks = part.reshape(b, h, SCALE, w, SCALE).transpose(0, 1, 3, 2, 4)
    values = blocks.reshape(-1, SCALE * SCALE).astype("float64") * 10000
    valid = low.reshape(-1) > 0
    values.clip(1, 65535, out=values)
    values[~valid] = 0
    base = np.floor(values).astype("int32")
    target = np.rint(low.astype("float64").reshape(-1) * (10000 * SCALE * SCALE))
    target[valid] = target[valid].clip(SCALE * SCALE, 65535 * SCALE * SCALE)
    up = target.astype("int32") - base.sum(axis=1, dtype="int32")
    if np.any(up < 0) or np.any(up > (base < 65535).sum(axis=1)):
        raise ValueError("Estimate no longer matches its source blocks.")
    frac = values - base
    frac[base == 65535] = -1
    order = np.argsort(-frac, axis=1, kind="stable")
    # Each index occurs once per row. Applying the increments by rank avoids
    # repeated rounding of the same pixel near the quantization limits.
    ranks = np.arange(SCALE * SCALE)
    base[np.arange(len(up))[:, None], order] += ranks < up[:, None]
    tiles = base.astype("uint16").reshape(b, h, w, SCALE, SCALE)
    return tiles.transpose(0, 1, 3, 2, 4).reshape(part.shape)


def save_tif(path, a, crs, transform, names, tags=None, *, source_means=None):
    """Write compressed tiles in strips, with explicit scale and band names."""
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=a.shape[2],
        height=a.shape[1],
        count=a.shape[0],
        dtype="uint16",
        crs=crs,
        transform=transform,
        nodata=0 if a.shape[0] > 1 else None,
        compress="deflate",
        predictor=2,
        tiled=True,
        num_threads=2,
    ) as f:
        strip = 128 if source_means is not None else 256
        for r in range(0, a.shape[1], strip):
            part = a[:, r : r + strip]
            if not np.isfinite(part).all() or part.min() < -1e-6 or part.max() > 6.55351:
                raise ValueError("Unrepresentable output. Check reflectance scaling.")
            if source_means is None:
                dn = np.rint(part * 10000).clip(0, 65535).astype("uint16")
            else:
                dn = _encode_blocks(part, source_means[:, r // SCALE : (r + strip) // SCALE])
            f.write(dn, window=rasterio.windows.Window(0, r, a.shape[2], dn.shape[1]))
        f.scales = (0.0001,) * a.shape[0]
        if list(names) == NAMES:
            f.units = ("reflectance",) * len(names)
        for i, n in enumerate(names, 1):
            f.set_band_description(i, n)
        f.update_tags(**(tags or {}))


def check(low, high, *, encoding="auto"):
    """Check geometry, masks and source consistency independently of fine detail."""
    with rasterio.open(low) as a, rasterio.open(high) as b:
        if b.count != 4 or b.width != a.width * SCALE or b.height != a.height * SCALE:
            raise ValueError("The output must have four bands and exactly 4× the source rows and columns.")
        A = _read(a, encoding)
        ok = (A > 0).all(axis=0)
        same = a.crs == b.crs
        aligned = same and np.allclose(
            b.transform[:6], (a.transform * Affine.scale(1 / SCALE))[:6], atol=1e-6, rtol=0
        )
        corner = max(abs(p - q) for p, q in zip(a.bounds, b.bounds)) if same else None
        total = np.zeros(4, dtype="float64")
        mx = 0.0
        bad = 0
        for r in range(0, a.height, 64):
            mask = ok[r : r + 64]
            window = rasterio.windows.Window(0, r * SCALE, b.width, len(mask) * SCALE)
            raw = b.read(window=window, masked=True)
            B = raw.filled(0).astype("float32")
            invalid = np.ma.getmaskarray(raw) | ~np.isfinite(B) | (B <= 0)
            expected = mask.repeat(SCALE, 0).repeat(SCALE, 1)
            bad += int((invalid != ~expected).any(axis=0).sum())
            if mask.any():
                B[invalid] = 0
                if any(k != 1 for k in b.scales) or any(b.offsets):
                    B = B * np.array(b.scales)[:, None, None] + np.array(b.offsets)[:, None, None]
                elif np.issubdtype(raw.dtype, np.integer):
                    B /= 10000
                gap = np.abs(block_mean(B) - A[:, r : r + 64])[:, mask]
                total += gap.sum(axis=1, dtype="float64")
                mx = max(mx, float(gap.max()))
        count = int(ok.sum())
        return {
            "crs_low": str(a.crs),
            "crs_high": str(b.crs),
            "same_crs": same,
            "grid_aligned": bool(aligned),
            "corner_shift_m": corner,
            "pixel_low_m": a.res[0],
            "pixel_high_m": b.res[0],
            "size_low": f"{a.width} x {a.height}",
            "size_high": f"{b.width} x {b.height}",
            "valid_pixels": count,
            "valid_fraction": float(ok.mean()),
            "mask_mismatches": bad,
            "mean_error": float(total.mean() / count),
            "max_error": mx,
            "band_mae": dict(zip(NAMES, (total / count).tolist())),
            "passed": bool(aligned and not bad and mx <= 0.000101),
        }


def report_text(c, info):
    """Plain text audit readable without Python."""
    return "\n".join(
        [
            "GeoAstra | Processing report",
            "",
            *[f"{k} = {v}" for k, v in info.items()],
            "",
            "Grid and reflectance checks",
            f"CRS   {c['crs_low']} → {c['crs_high']}     Corner displacement (m)   {c['corner_shift_m']}",
            f"Grid   {c['size_low']} → {c['size_high']}     Pixel spacing   {c['pixel_low_m']} → {c['pixel_high_m']} m",
            f"Valid source pixels   {c['valid_pixels']} ({c['valid_fraction']:.1%})",
            f"Output pixels with a different validity mask   {c['mask_mismatches']}",
            "Mean absolute 4 × 4 block error by band (reflectance)",
            *[f"  {k}    {v:.8f}" for k, v in c["band_mae"].items()],
            f"Maximum absolute error   {c['max_error']:.8f}    Limit   0.000101",
            "PASS" if c["passed"] else "FAIL",
            "",
            "Block means are constrained by design.",
            "The 2.5 m grid contains estimates. This check cannot validate subpixel features.",
            "Use original observations for measurements. Validate estimates against independent imagery.",
        ]
    ), c["passed"]


def picture(lr, hr, path, title=""):
    """Before and after, with the same colours."""
    from matplotlib.figure import Figure

    lo, hi = stretch_of(lr)
    def f(a):
        rgb = np.clip((a[:3].transpose(1, 2, 0) - lo) / (hi - lo), 0, 1)
        rgb[a[0] <= 0] = 0
        return rgb
    H, W = lr.shape[1:]
    n = min(H, W, max(48, min(H, W) // 3))
    r, c = (H - n) // 2, (W - n) // 2
    stride = max(1, int(np.ceil(max(hr.shape[1:]) / 1400)))
    fig = Figure(figsize=(11, 11.6), layout="constrained")
    ax = fig.subplots(2, 2)
    s = SCALE
    for a, im, t in (
        (ax[0, 0], f(lr), "Before · Original 10 m"),
        (ax[0, 1], f(hr[:, ::stride, ::stride]), "After · Estimated 2.5 m grid"),
        (ax[1, 0], f(lr[:, r : r + n, c : c + n]), "Before · 10 m detail"),
        (ax[1, 1], f(hr[:, r * s : (r + n) * s, c * s : (c + n) * s]), "After · Estimated detail"),
    ):
        a.imshow(im, interpolation="nearest")
        a.set_title(t, fontsize=14)
        a.axis("off")
    fig.suptitle(title, fontsize=13)
    fig.savefig(path, dpi=110)


def map_overlay(a, crs, transform, stretch, sharp=True, max_px=1536):
    """Turn an image into a picture that sits at its true place on the web map.
    Returns (address of the picture, ((south, west), (north, east)))."""
    from PIL import Image
    from rasterio.enums import Resampling
    from rasterio.warp import calculate_default_transform, reproject

    h, w = a.shape[1:]
    box = rasterio.transform.array_bounds(h, w, transform)
    k = 1 if sharp else SCALE  # the 10 m picture gets the same fine grid, so its real pixels stay visible
    t, W, H = calculate_default_transform(crs, "EPSG:3857", w * k, h * k, *box)
    small = max(1.0, max(W, H) / max_px)
    W, H = int(np.ceil(W / small)), int(np.ceil(H / small))
    t = t * Affine.scale(small)
    lo, hi = (np.broadcast_to(x, (3,)) for x in stretch)
    rgb = np.empty((3, h, w), dtype="uint8")
    for i in range(3):
        rgb[i] = np.clip((a[i] - lo[i]) / max(hi[i] - lo[i], 1e-6), 0, 1) * 254 + 1
        rgb[i, a[0] == 0] = 0
    out = np.zeros((4, H, W), "uint8")
    how = Resampling.nearest if not sharp else (Resampling.average if small > 1.5 else Resampling.bilinear)
    reproject(
        rgb,
        out[:3],
        src_nodata=0,
        src_transform=transform,
        src_crs=crs,
        dst_transform=t,
        dst_crs="EPSG:3857",
        resampling=how,
    )
    reproject(
        (a[0] > 0).astype("uint8") * 255,
        out[3],
        src_transform=transform,
        src_crs=crs,
        dst_transform=t,
        dst_crs="EPSG:3857",
        resampling=Resampling.nearest,
    )
    f = io.BytesIO()
    # Keep a single model patch lossless. Bound the transfer size for large AOIs.
    Image.fromarray(out.transpose(1, 2, 0)).save(
        f, "WEBP", lossless=max(H, W) <= 768, quality=94, method=2
    )
    west, south, east, north = transform_bounds(
        "EPSG:3857", "EPSG:4326", *rasterio.transform.array_bounds(H, W, t)
    )
    return "data:image/webp;base64," + base64.b64encode(f.getvalue()).decode(), ((south, west), (north, east))


def stretch_of(lr):
    """The colour limits of the original image. Both pictures use the same limits, so they can be compared."""
    ok = (lr > 0).all(axis=0)
    samples = lr[:3, ok]
    lo, hi = np.percentile(samples, (2, 98), axis=1).astype("float32")
    # Use the band range if the percentile interval collapses. A uniform
    # channel has no edges to stretch, so retain a bounded linear display.
    flat = hi - lo < 1e-6
    lo[flat], hi[flat] = samples.min(axis=1)[flat], samples.max(axis=1)[flat]
    flat = hi - lo < 1e-6
    lo[flat], hi[flat] = 0, np.maximum(1, hi[flat])
    return lo, hi


def detail_pair(low, high, lat, lon, stretch, size=42):
    """Render matched source and estimate windows directly from the GeoTIFFs."""
    from PIL import Image
    from rasterio.warp import transform
    from rasterio.windows import Window

    lo, hi = stretch

    def display(ds, window):
        pixels = ds.read([1, 2, 3], window=window, masked=True).astype("float32")
        rgb = pixels.filled(0).transpose(1, 2, 0) * 0.0001
        rgba = np.empty((*rgb.shape[:2], 4), dtype="uint8")
        rgba[:, :, :3] = np.clip((rgb - lo) / (hi - lo), 0, 1) * 255
        rgba[:, :, 3] = (~np.ma.getmaskarray(pixels).any(axis=0)) * 255
        return rgba

    with rasterio.open(low) as a, rasterio.open(high) as b:
        x, y = transform("EPSG:4326", a.crs, [lon], [lat])
        row, col = a.index(x[0], y[0])
        if not (0 <= row < a.height and 0 <= col < a.width):
            raise ValueError("Outside the image.")
        n = min(size, a.width, a.height)
        top = min(max(0, row - n // 2), a.height - n)
        left = min(max(0, col - n // 2), a.width - n)
        original = display(a, Window(left, top, n, n)).repeat(SCALE, 0).repeat(SCALE, 1)
        estimate = display(b, Window(left * SCALE, top * SCALE, n * SCALE, n * SCALE))
    divider = np.zeros((n * SCALE, 4, 4), dtype="uint8")
    pair = np.concatenate([original, divider, estimate], axis=1)
    f = io.BytesIO()
    Image.fromarray(pair).save(f, "PNG", compress_level=2)
    return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()

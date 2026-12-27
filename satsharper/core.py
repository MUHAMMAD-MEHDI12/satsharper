"""The image work: read, sharpen, keep the measured values, save and check. No screen code here."""
import base64, io
import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import Affine
from rasterio.warp import transform_bounds

SCALE = 4                       # 10 m -> 2.5 m
TILE, OVERLAP = 128, 24         # the AI model was trained on 128 x 128 pixels
MAX_KM = 10                     # largest side of the area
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
    left, bottom, right, top = transform_bounds("EPSG:4326", crs, *bounds_of(geom), densify_pts=21)
    size = t.a
    c0, c1 = np.floor((left - t.c) / size), np.ceil((right - t.c) / size)
    r0, r1 = np.floor((t.f - top) / size), np.ceil((t.f - bottom) / size)
    w, h = int(c1 - c0), int(r1 - r0)
    if max(w, h) * size > MAX_KM * 1000:
        raise ValueError(f"The area is {w*size/1000:.1f} x {h*size/1000:.1f} km. Please keep each side under {MAX_KM} km.")
    if min(w, h) < 8:
        raise ValueError("The area is too small. Please draw a bigger box.")
    return w, h, Affine(size, 0, t.c + c0 * size, 0, -size, t.f - r0 * size)


# ---------------- low-resolution image ----------------
def read_low_res(data):
    """GeoTIFF bytes -> reflectance (4, H, W), coordinate system, transform."""
    with MemoryFile(data) as m, m.open() as src:
        if src.count < 4:
            raise ValueError("The image needs 4 bands in this order: red, green, blue, near-infrared (B4, B3, B2, B8).")
        if src.crs is None:
            raise ValueError("This image has no coordinate system, so its place on the map is unknown.")
        if not src.crs.is_projected:
            raise ValueError("Please use an image in metres (UTM), not in degrees.")
        if src.transform.b or src.transform.d:
            raise ValueError("Rotated images are not supported.")
        px = abs(src.transform.a)
        if not 9 <= px <= 11:
            raise ValueError(f"The pixel size is {px:g} m. This AI model was trained only for 10 m Sentinel-2 images, "
                             "so its result would not be reliable here.")
        a = src.read([1, 2, 3, 4]).astype("float32")
        if src.nodata is not None and np.isfinite(src.nodata):
            a[a == src.nodata] = 0
        crs, t = src.crs, src.transform
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    if a.max() > 2:
        a = a / 10000.0
    a[:, (a <= 0).any(axis=0)] = 0          # a pixel is used only if all 4 bands are there
    if not a.any():
        raise ValueError("The image is empty in this area.")
    return a, crs, t


# ---------------- super-resolution ----------------
def block_mean(x, s=SCALE):
    b, h, w = x.shape
    return x.reshape(b, h // s, s, w // s, s).mean(axis=(2, 4))


def keep_measured_values(hr, lr):
    """Make the mean of every 4 x 4 block equal to the measured 10 m value, with no negative values.
    The AI detail stays; it only becomes weaker where it would go below zero."""
    up = lambda x: np.repeat(np.repeat(x, SCALE, axis=1), SCALE, axis=2)
    b, h, w = lr.shape
    detail = hr - up(block_mean(hr))
    low = detail.reshape(b, h, SCALE, w, SCALE).min(axis=(2, 4))          # most negative detail in the block
    room = np.maximum(lr - 1e-4, 0)
    k = np.where(-low > room, room / np.maximum(-low, 1e-12), 1.0)
    return (up(lr) + detail * up(k)).astype("float32") * up(lr[:1] > 0)


def _starts(n):
    if n <= TILE:
        return [0]
    s = list(range(0, n - TILE, TILE - OVERLAP))
    return s + [n - TILE]


def super_resolve(lr, model, seed=42, progress=None):
    """model: (1, 4, 128, 128) reflectance -> (1, 4, 512, 512). Big images are cut in tiles and joined softly."""
    import torch
    b, H, W = lr.shape
    ph, pw = max(0, TILE - H), max(0, TILE - W)
    x = np.pad(lr, ((0, 0), (0, ph), (0, pw)), mode="symmetric") if ph or pw else lr
    h, w = x.shape[1:]
    out = np.zeros((b, h * SCALE, w * SCALE), "float64")
    tot = np.zeros((h * SCALE, w * SCALE), "float64")
    ramp = np.minimum(np.arange(TILE * SCALE) + 1, np.arange(TILE * SCALE)[::-1] + 1)
    ramp = np.minimum(ramp / (OVERLAP * SCALE), 1.0)
    weight = np.outer(ramp, ramp)
    jobs = [(r, c) for r in _starts(h) for c in _starts(w)]
    torch.manual_seed(seed)
    for i, (r, c) in enumerate(jobs):
        t = torch.from_numpy(x[None, :, r:r + TILE, c:c + TILE].copy())
        with torch.no_grad():
            y = model(t)[0].float().cpu().numpy()
        rr, cc = r * SCALE, c * SCALE
        out[:, rr:rr + TILE * SCALE, cc:cc + TILE * SCALE] += y * weight
        tot[rr:rr + TILE * SCALE, cc:cc + TILE * SCALE] += weight
        if progress:
            progress(i + 1, len(jobs))
    return keep_measured_values((out / tot)[:, :H * SCALE, :W * SCALE], lr)


def uncertainty(lr, model, runs=5, progress=None):
    """Run the AI several times. Where the answers differ, the detail is less sure."""
    n = {"k": 0}
    def p(i, m):
        if progress:
            progress(n["k"] * m + i, runs * m)
    s = []
    for k in range(runs):
        n["k"] = k
        s.append(super_resolve(lr, model, seed=100 + k, progress=p))
    return np.std(np.stack(s), axis=0).mean(axis=0, keepdims=True).astype("float32")


# ---------------- save and check ----------------
def save_tif(path, a, crs, transform, names, tags=None):
    """Same units as Sentinel-2: reflectance x 10000, 0 = no data."""
    d = np.clip(np.rint(a * 10000), 0, 65535).astype("uint16")
    with rasterio.open(path, "w", driver="GTiff", width=a.shape[2], height=a.shape[1], count=a.shape[0],
                       dtype="uint16", crs=crs, transform=transform, nodata=0 if a.shape[0] > 1 else None,
                       compress="deflate", predictor=2, tiled=True) as f:
        f.write(d)
        for i, n in enumerate(names, 1):
            f.set_band_description(i, n)
        f.update_tags(**(tags or {}))


def check(low, high):
    """Read both files back from disk and prove that place and values were kept."""
    with rasterio.open(low) as a, rasterio.open(high) as b:
        A, B = a.read().astype("float64"), b.read().astype("float64")
        ok = (A > 0).all(axis=0)
        gap = (block_mean(B) - A)[:, ok]
        corner = max(abs(p - q) for p, q in zip(a.bounds, b.bounds))
        return {"crs_low": str(a.crs), "crs_high": str(b.crs), "same_crs": a.crs == b.crs,
                "corner_shift_m": float(corner), "pixel_low_m": a.res[0], "pixel_high_m": b.res[0],
                "size_low": f"{a.width} x {a.height}", "size_high": f"{b.width} x {b.height}",
                "mean_error": float(np.abs(gap).mean() / 10000), "max_error": float(np.abs(gap).max() / 10000)}


def report_text(c, info):
    good = c["same_crs"] and c["corner_shift_m"] < 0.01 and c["max_error"] < 0.001
    return "\n".join([
        "SATSHARPER: CHECK REPORT", "",
        *[f"{k}: {v}" for k, v in info.items()], "",
        "1. PLACE ON THE MAP",
        f"   Coordinate system: {c['crs_low']} -> {c['crs_high']}  ({'same' if c['same_crs'] else 'DIFFERENT'})",
        f"   Shift of the corners: {c['corner_shift_m']:.3f} m",
        f"   Pixel size: {c['pixel_low_m']:g} m -> {c['pixel_high_m']:g} m",
        f"   Pixels: {c['size_low']} -> {c['size_high']}", "",
        "2. MEASURED VALUES",
        "   Every 4 x 4 block of new pixels was averaged and compared with the original pixel.",
        f"   Mean difference: {c['mean_error']:.6f} reflectance",
        f"   Largest difference: {c['max_error']:.6f} reflectance", "",
        "RESULT: " + ("PASSED. Place and measured values were kept." if good else "PLEASE CHECK. Something changed."), "",
        "IMPORTANT",
        "   The 10 m values are measured by the satellite. The detail inside each 10 m pixel is estimated by AI.",
        "   Use the high-resolution image to look and to map. Use the original 10 m image for measurements.", "",
        "Model: LDSR-S2, ESA OpenSR. Donike et al. (2025), IEEE JSTARS, doi:10.1109/JSTARS.2025.3542220",
        "Data: contains modified Copernicus Sentinel-2 data"]), good


def picture(lr, hr, path, title=""):
    """Before and after, with the same colours."""
    from matplotlib.figure import Figure
    lo, hi = stretch_of(lr)
    f = lambda a: np.clip((a[:3].transpose(1, 2, 0) - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.8
    H, W = lr.shape[1:]
    n = min(H, W, max(48, min(H, W) // 3)); r, c = (H - n) // 2, (W - n) // 2
    fig = Figure(figsize=(11, 11.6), layout="constrained")
    ax = fig.subplots(2, 2)
    s = SCALE
    for a, im, t in ((ax[0, 0], f(lr), "Original, 10 m"), (ax[0, 1], f(hr), "Super-resolution, 2.5 m"),
                     (ax[1, 0], f(lr[:, r:r+n, c:c+n]), "Zoom of the centre, 10 m"),
                     (ax[1, 1], f(hr[:, r*s:(r+n)*s, c*s:(c+n)*s]), "Zoom of the centre, 2.5 m")):
        a.imshow(im, interpolation="nearest"); a.set_title(t, fontsize=14); a.axis("off")
    fig.suptitle(title, fontsize=13)
    fig.savefig(path, dpi=110)


def map_overlay(a, crs, transform, stretch, sharp=True, max_px=4096):
    """Turn an image into a picture that sits at its true place on the web map.
    Returns (address of the picture, ((south, west), (north, east)))."""
    from PIL import Image
    from rasterio.enums import Resampling
    from rasterio.warp import calculate_default_transform, reproject
    h, w = a.shape[1:]
    box = rasterio.transform.array_bounds(h, w, transform)
    k = 1 if sharp else SCALE                       # the 10 m picture gets the same fine grid, so its real pixels stay visible
    t, W, H = calculate_default_transform(crs, "EPSG:3857", w * k, h * k, *box)
    small = max(1.0, max(W, H) / max_px)
    W, H = int(np.ceil(W / small)), int(np.ceil(H / small))
    t = t * Affine.scale(small)
    lo, hi = stretch
    rgb = np.clip((a[:3] - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.8 * 255
    out = np.zeros((4, H, W), "float32")
    how = Resampling.nearest if not sharp else (Resampling.average if small > 1.5 else Resampling.bilinear)
    reproject(rgb.astype("float32"), out[:3], src_transform=transform, src_crs=crs, dst_transform=t, dst_crs="EPSG:3857", resampling=how)
    reproject((a[:3] > 0).all(axis=0).astype("float32") * 255, out[3], src_transform=transform, src_crs=crs,
              dst_transform=t, dst_crs="EPSG:3857", resampling=Resampling.nearest)
    f = io.BytesIO()
    Image.fromarray(np.rint(out).clip(0, 255).astype("uint8").transpose(1, 2, 0), "RGBA").save(f, "WEBP", quality=85, method=2)
    west, south, east, north = transform_bounds("EPSG:3857", "EPSG:4326", *rasterio.transform.array_bounds(H, W, t))
    return "data:image/webp;base64," + base64.b64encode(f.getvalue()).decode(), ((south, west), (north, east))


def stretch_of(lr):
    """The colour limits of the original image. Both pictures use the same limits, so they can be compared."""
    ok = (lr > 0).all(axis=0)
    return float(np.percentile(lr[:3][:, ok], 1)), float(np.percentile(lr[:3][:, ok], 99))

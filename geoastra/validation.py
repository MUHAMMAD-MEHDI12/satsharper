"""Separate reconstruction diagnostics from enforced consistency."""

from pathlib import Path
import numpy as np
import rasterio
from .engine import block_mean, super_resolve, cubic
from .core import NAMES


def _metrics(errors, count):
    mae, mse, bias = errors / count
    return {
        "mae": float(mae.mean()),
        "rmse": float(np.sqrt(mse.mean())),
        "bias": float(bias.mean()),
        "band_rmse": dict(zip(NAMES, np.sqrt(mse).tolist())),
    }


def _sums(delta):
    return np.stack([np.abs(delta).sum(axis=1), np.square(delta).sum(axis=1), delta.sum(axis=1)])


def reduced_resolution(lr: np.ndarray, model=None, *, seed: int = 42, refine=False) -> dict:
    """Simulate 40 m box averages and reconstruct known 10 m cells. This
    proxy cannot measure the accuracy of features estimated on a 2.5 m grid."""
    h, w = (n // 4 * 4 for n in lr.shape[1:])
    if min(h, w) < 8:
        return {"status": "skipped", "reason": "Requires at least 8 × 8 input pixels."}
    target = lr[:, :h, :w]
    usable = (target > 0).all(axis=0) & np.isfinite(target).all(axis=0)
    full = usable.reshape(h // 4, 4, w // 4, 4).all(axis=(1, 3))
    if not full.any():
        return {"status": "skipped", "reason": "No complete valid 4 × 4 blocks."}
    coarse = block_mean(target)
    coarse[:, ~full] = 0
    valid = full.repeat(4, 0).repeat(4, 1)
    count = int(valid.sum())

    def score(pred):
        return _metrics(_sums(pred[:, valid].astype("float64") - target[:, valid]), count)

    return {
        "status": "ok",
        "protocol": "40 m box mean to 10 m proxy only",
        "pixels": count,
        "nearest": score(coarse.repeat(4, 1).repeat(4, 2)),
        "bicubic": score(cubic(coarse, correct=False)),
        "cpu": score(cubic(coarse)),
        "estimate": score(super_resolve(coarse, model, seed=seed, refine=refine)),
    }


def validate_reference(estimate, reference, *, reference_scale: float = 1.0, error_map=None) -> dict:
    """Compare independent co-registered RGB-NIR reflectance to GeoAstra.
    File scales/offsets apply first. Use reference_scale=0.0001 for untagged DN.
    There is no implicit reprojection, band matching or registration.
    """
    if not np.isfinite(reference_scale) or reference_scale <= 0:
        raise ValueError("Supply a positive finite reference scale.")
    if error_map and Path(error_map).exists():
        raise FileExistsError("Choose an unused error map path.")
    with rasterio.open(estimate) as a, rasterio.open(reference) as b:
        if (
            not a.crs
            or not a.crs.is_projected
            or a.crs != b.crs
            or a.count != 4
            or b.count != 4
            or a.shape != b.shape
            or not np.isclose(a.crs.linear_units_factor[1], 1)
            or not np.allclose(a.transform[:6], b.transform[:6], rtol=0, atol=1e-6)
            or not np.allclose(
                [a.transform.a, a.transform.b, a.transform.d, a.transform.e],
                (2.5, 0, 0, -2.5),
                rtol=0,
                atol=1e-6,
            )
        ):
            raise ValueError(
                "Reference and estimate need matching 2.5 m grids, CRS, extent and four RGB-NIR bands."
            )
        if {"GeoAstra", "SatSharper"}.intersection(b.tags()) or Path(estimate).resolve() == Path(reference).resolve():
            raise ValueError("Choose an independent reference. A GeoAstra estimate cannot validate itself.")
        if rasterio.enums.ColorInterp.alpha in b.colorinterp:
            raise ValueError("The reference needs four spectral bands. Alpha is not a NIR band.")
        if reference_scale != 1.0 and (any(k != 1 for k in b.scales) or any(b.offsets)):
            raise ValueError("This file already has scale metadata. Choose Metadata / reflectance.")
        for label, allowed in zip(
            b.descriptions,
            (("red", "b04", "b4"), ("green", "b03", "b3"), ("blue", "b02", "b2"), ("nir", "b08", "b8")),
        ):
            label = (label or "").strip().lower()
            if (label in NAMES or (label.startswith("b") and label[1:].isdigit())) and label not in allowed:
                raise ValueError("Check reference band order. Expected red, green, blue, NIR.")
        sums = np.zeros((3, 4), dtype="float64")
        count = 0
        if error_map:
            error = np.full(a.shape, np.nan, dtype="float32")
        for _, win in a.block_windows(1):

            def values(src):
                arr = src.read(window=win, masked=True).astype("float64").filled(np.nan)
                return arr * np.asarray(src.scales)[:, None, None] + np.asarray(src.offsets)[:, None, None]

            actual = values(b) * reference_scale
            diff = values(a) - actual
            valid = np.isfinite(diff).all(axis=0)
            if valid.any() and (actual[:, valid].max() > 6.5535 or actual[:, valid].min() < -1):
                raise ValueError(
                    "Check reference reflectance units. For untagged scaled integers select DN ÷ 10,000."
                )
            if error_map:
                part = np.abs(diff).mean(axis=0)
                part[~valid] = np.nan
                error[win.toslices()] = part
            sums += _sums(diff[:, valid])
            count += int(valid.sum())
        if not count:
            raise ValueError("No common valid reference pixels.")
        if error_map:
            with rasterio.open(
                error_map,
                "w",
                driver="GTiff",
                dtype="float32",
                count=1,
                width=a.width,
                height=a.height,
                crs=a.crs,
                transform=a.transform,
                nodata=np.nan,
                compress="deflate",
            ) as f:
                f.write(error, 1)
                f.set_band_description(1, "Mean absolute RGB-NIR error (reflectance)")
        return {"pixels": count, "common_fraction": count / (a.height * a.width), **_metrics(sums, count)}

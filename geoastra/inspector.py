"""Small, local pixel calculations. Class hints are screening rules, not a trained model."""

from html import escape
from math import isfinite

import numpy as np
from rasterio.transform import rowcol

_BANDS = {
    "blue": ("blue", "b02", "b2"),
    "green": ("green", "b03", "b3"),
    "red": ("red", "b04", "b4"),
    "nir": ("nir", "b08", "b8"),
    "swir": ("swir", "swir1", "swir_1", "b11"),
}
_CLASSES = ("Water", "Vegetation", "Built-up", "Other")


def _spectral(image, row, col):
    bands = {n.strip().lower(): float(a[row, col])
             for n, u, a in zip(image.names, image.units, image._data)
             if str(u).strip().lower() in ("reflectance", "surface reflectance")}
    spectrum = {}
    for name, aliases in _BANDS.items():
        value = next((bands[k] for k in aliases if k in bands), None)
        if value is not None and isfinite(value):
            spectrum[name] = value
    if image._swir is not None and "nir" in spectrum:
        sw = float(image._swir[row, col])
        if isfinite(sw):
            spectrum["swir"] = sw
    return spectrum


def _ratio(a, b):
    if a is None or b is None or a < 0 or b < 0 or a + b == 0:
        return None
    return (a - b) / (a + b)


def _indices(spectrum):
    nir = spectrum.get("nir")
    return {
        "NDVI": _ratio(nir, spectrum.get("red")),
        "NDWI": _ratio(spectrum.get("green"), nir),
        "NDBI": _ratio(spectrum.get("swir"), nir),
    }


def _cover(indices):
    vegetation, water, built = (indices[k] for k in ("NDVI", "NDWI", "NDBI"))
    if vegetation is None or water is None:
        return None
    if water > 0.15 and vegetation <= 0:
        return "Water"
    if vegetation >= 0.35:
        return "Vegetation"
    if built is not None and built >= 0.1 and vegetation < 0.2 and water < 0:
        return "Built-up"
    return "Uncertain"


def describe(image, row, col):
    """Describe a single location using explicitly identified reflectance bands."""
    spectrum = _spectral(image, row, col) if row is not None else {}
    indices = _indices(spectrum)
    cover = _cover(indices)
    return dict(spectrum=spectrum, indices=indices, land_cover=cover,
                validation=image._validation.get(cover))


def validate(image, points, column):
    """Measure precision by predicted class at independent labelled points on this scene."""
    import pandas as pd

    if image.tags.get("GEOASTRA_RESAMPLING") or "estimat" in image.label.lower():
        raise ValueError("Validate on the original measurements, before changing the grid.")
    if (getattr(points, "crs", None) is None or points.empty or column not in points
            or not (points.geom_type == "Point").all() or points.is_empty.any()):
        raise ValueError("Supply labelled points with a CRS and a land-cover column.")
    labels = {k.casefold(): k for k in _CLASSES}
    truth = [labels.get(str(v).strip().casefold()) for v in points[column]]
    if None in truth:
        raise ValueError("Use Water, Vegetation, Built-up or Other as reference labels.")
    coords = points.geometry.to_crs(image.crs)
    rows, cols = rowcol(image.transform, coords.x.to_numpy(), coords.y.to_numpy())
    if len(set(zip(rows, cols))) != len(rows):
        raise ValueError("Use only one independent reference point per source pixel.")
    predicted = []
    for r, c in zip(rows, cols):
        if not (0 <= r < image.shape[1] and 0 <= c < image.shape[2]):
            raise ValueError("A reference point falls outside the scene.")
        cover = _cover(_indices(_spectral(image, r, c)))
        if cover is None:
            raise ValueError("Each point needs valid green, red and near-infrared reflectance.")
        predicted.append(cover)
    table = pd.crosstab(pd.Series(predicted, name="prediction"), pd.Series(truth, name="reference"))
    table = table.reindex(index=[*_CLASSES[:3], "Uncertain"], columns=_CLASSES, fill_value=0)
    scores = {}
    for label in _CLASSES[:3]:
        total = int(table.loc[label].sum())
        if total:
            matches = int(table.loc[label, label])
            scores[label] = dict(matches=matches, samples=total, precision=matches / total)
    table["precision"] = [scores.get(k, {}).get("precision", np.nan) for k in table.index]
    image._validation = scores
    return table


def _plot(spectrum):
    """Band order is categorical. No interpolation of wavelengths or missing channels."""
    if len(spectrum) < 2:
        return ""
    lo, hi = min(0, min(spectrum.values())), max(0.1, max(spectrum.values()))
    xy, labels = [], []
    for i, (name, value) in enumerate(spectrum.items()):
        x = 34 + i * 248 / (len(spectrum) - 1)
        y = 43 - 35 * (value - lo) / (hi - lo)
        xy.append(f"{x:.1f},{y:.1f}")
        labels.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.3" fill="#007465"/>'
                      f'<text x="{x:.1f}" y="57" text-anchor="middle">{name.upper()}</text>')
    return (
        '<svg role="img" aria-label="Reflectance by band" viewBox="0 0 310 61" '
        'style="display:block;width:100%;height:62px;font:10px system-ui;fill:#214658">'
        '<path d="M29 8H300M29 43H300" stroke="#b3cfcb"/>'
        f'<text x="0" y="11">{hi:.2f}</text><text x="0" y="44">{lo:.2f}</text>'
        f'<polyline points="{" ".join(xy)}" fill="none" stroke="#007465" stroke-width="2"/>'
        + "".join(labels) + "</svg>"
    )


def render(report):
    values, units = report["values"], report["units"]
    if not any(isfinite(v) for v in values.values()):
        return "No valid pixel here."
    fields = []
    for (name, value), unit in zip(values.items(), units):
        number = "No data" if not isfinite(value) else (
            f"{value:.4f}" if unit == "reflectance" else f"{value:.8g}")
        fields.append(f"<b>{escape(name)}</b> {number}")
    context = " · ".join(escape(str(x)) for x in
                         (report["label"], report["date"], *dict.fromkeys(units)) if x)
    result = [f'<div style="font-size:12px;line-height:1.45;color:#143749">{context}',
              f'<br>{report["lat"]:.6f}, {report["lon"]:.6f}<br>', " · ".join(fields)]
    spectrum = report["spectrum"]
    if not spectrum:
        return "".join(result) + "</div>"
    if report.get("original"):
        result.append("<br><b>Indices and spectrum from the 10 m source</b>")
    if report.get("auxiliary"):
        result.append(f'<br>SWIR · B11 (20 m) <b>{spectrum["swir"]:.4f}</b>')
    elif "nir" in spectrum and "swir" not in spectrum:
        result.append("<br>" + escape(report.get("swir_status") or "NDBI needs SWIR (B11)."))
    if any(v is not None for v in report["indices"].values()):
        cells = []
        for name, value in report["indices"].items():
            text = f"{value:.3f}" if value is not None else "—"
            cells.append(f'<span>{name} <b>{text}</b></span>')
        result.append('<div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;'
                      'margin-top:4px;padding:3px 0;border-block:1px solid #b3cfcb">' + "".join(cells) + "</div>")
    result.append(_plot(spectrum))
    cover = report["land_cover"]
    if cover:
        hint = {"Uncertain": "Uncertain or mixed", "Built-up": "Possible built-up · also check bare soil"}
        result.append(f'<b>Cover estimate</b> · {hint.get(cover, cover)}')
        score = report["validation"]
        if score:
            result.append(f'<br>Reference precision {score["precision"]:.0%} '
                          f'({score["matches"]}/{score["samples"]} for this class)')
        elif cover != "Uncertain":
            result.append("<br>Confidence unavailable · no class validation")
    return "".join(result) + "</div>"

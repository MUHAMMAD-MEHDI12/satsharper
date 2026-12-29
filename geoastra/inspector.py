"""Original-grid indices, exploratory screening and supervised CPU land-cover analysis."""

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
CLASSES = ("Water", "Vegetation", "Built-up", "Bare soil", "Other")
COLORS = ((34, 125, 183), (40, 141, 88), (202, 75, 63), (215, 167, 90), (131, 130, 149))
BASE = ("blue", "green", "red", "nir", "NDVI", "NDWI")
EXTRA = ("swir", "NDBI", "BSI", "MNDWI", "IBI")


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
    if a is None or b is None:
        return None
    if np.ndim(a) or np.ndim(b):
        good = (a >= 0) & (b >= 0) & (a + b > 0)
        return np.divide(a - b, a + b, out=np.full_like(a + b, np.nan, dtype="float64"), where=good)
    if a < 0 or b < 0 or a + b == 0:
        return None
    return (a - b) / (a + b)


def _indices(spectrum):
    # Xu's direct reflectance form of IBI. 1 + ND equals twice the
    # first band's share and avoids a signed index in the denominator.
    b, g, r, n, s = (spectrum.get(k) for k in _BANDS)
    vi, wi = _ratio(n, r), _ratio(g, n)
    bi, mw = _ratio(s, n), _ratio(g, s)
    soil = ibi = None
    if all(v is not None for v in (s, r, n, b)):
        if np.ndim(s):
            good = (s >= 0) & (r >= 0) & (n >= 0) & (b >= 0)
            soil = np.where(good, _ratio(s + r, n + b), np.nan)
        elif min(s, r, n, b) >= 0:
            soil = _ratio(s + r, n + b)
    if all(v is not None for v in (bi, vi, mw)):
        ibi = _ratio(1 + bi, 1 + (vi + mw) / 2)
    return dict(NDVI=vi, NDWI=wi, NDBI=bi, BSI=soil, MNDWI=mw, IBI=ibi)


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


def _features(spectrum, indices, names):
    data = {**spectrum, **indices}
    return [data.get(name) for name in names]


def describe(image, row, col):
    """Use the trained model only for pixels with every required input."""
    spectrum = _spectral(image, row, col) if row is not None else {}
    indices = _indices(spectrum)
    model = image._classifier
    if model is None:
        cover = _cover(indices)
    else:
        values = _features(spectrum, indices, model["features"])
        cover = None if None in values else str(model["forest"].predict([values])[0])
    return dict(spectrum=spectrum, indices=indices, land_cover=cover,
                classifier="Random Forest" if model else "Screening rules",
                validation=image._validation.get(cover))


def _points(image, points, column):
    if image.tags.get("GEOASTRA_RESAMPLING") or "estimat" in image.label.lower():
        raise ValueError("Use original measurements for training and validation.")
    if (getattr(points, "crs", None) is None or points.empty or column not in points
            or not (points.geom_type == "Point").all() or points.is_empty.any()):
        raise ValueError("Supply labelled points with a CRS and a land-cover column.")
    labels = {k.casefold(): k for k in CLASSES}
    labels.update({"built up": "Built-up", "builtup": "Built-up", "bare-soil": "Bare soil"})
    truth = [labels.get(str(v).strip().casefold()) for v in points[column]]
    if None in truth:
        raise ValueError("Use Water, Vegetation, Built-up, Bare soil or Other as reference labels.")
    coords = points.geometry.to_crs(image.crs)
    rows, cols = rowcol(image.transform, coords.x.to_numpy(), coords.y.to_numpy())
    if len(set(zip(rows, cols))) != len(rows):
        raise ValueError("Use only one independent reference point per source pixel.")
    if ((rows < 0) | (rows >= image.shape[1]) | (cols < 0) | (cols >= image.shape[2])).any():
        raise ValueError("A reference point falls outside the scene.")
    return truth, list(zip(rows, cols))


def _samples(image, pixels, names):
    rows = []
    for row, col in pixels:
        spectrum = _spectral(image, row, col)
        values = _features(spectrum, _indices(spectrum), names)
        if None in values:
            raise ValueError("A point has missing reflectance or an undefined index. Check cloud masks and bands.")
        rows.append(values)
    return np.asarray(rows, dtype="float32")


def _groups(image, pixels):
    # Sentinel-2 B11 is measured on a coarser UTM grid. Keep neighbouring
    # training and evaluation points that use the same SWIR cell together.
    if image._swir is not None:
        t = image.transform
        return {(int((t.c + (c + .5)*t.a)//20), int((t.f + (r + .5)*t.e)//20)) for r, c in pixels}
    return set(pixels)


def train(image, points, column, seed):
    """Fit only from explicit reference labels, with a single CPU worker."""
    from collections import Counter
    from sklearn.ensemble import RandomForestClassifier

    truth, pixels = _points(image, points, column)
    counts = Counter(truth)
    if len(counts) < 2 or min(counts.values()) < 2:
        raise ValueError("Use at least two classes and two different pixels per class for training.")
    has_swir = image._swir is not None or any(n.lower() in _BANDS["swir"] for n in image.names)
    names = BASE + EXTRA if has_swir else BASE
    x = _samples(image, pixels, names)
    forest = RandomForestClassifier(n_estimators=80, max_depth=16, class_weight="balanced",
                                    n_jobs=1, random_state=seed)
    forest.fit(x, truth)
    image._classifier = dict(forest=forest, features=names, groups=_groups(image, pixels),
                             counts=dict(counts), seed=seed)
    image._validation = {}
    return dict(samples=len(truth), classes=dict(counts), features=names, seed=seed)


def validate(image, points, column):
    """A confusion matrix with predictions down rows, references across columns."""
    import pandas as pd

    truth, pixels = _points(image, points, column)
    model = image._classifier
    if model:
        if model["groups"] & _groups(image, pixels):
            raise ValueError("Validation overlaps training pixels or SWIR cells. Use independent locations.")
        predicted = model["forest"].predict(_samples(image, pixels, model["features"])).tolist()
    else:
        predicted = [_cover(_indices(_spectral(image, r, c))) for r, c in pixels]
        if None in predicted:
            raise ValueError("Each point needs valid green, red and near-infrared reflectance.")
    table = pd.crosstab(pd.Series(predicted, name="prediction"), pd.Series(truth, name="reference"))
    table = table.reindex(index=[*CLASSES, "Uncertain"], columns=CLASSES, fill_value=0)
    scores = {}
    for label in CLASSES:
        total = int(table.loc[label].sum())
        if total:
            matches = int(table.loc[label, label])
            scores[label] = dict(matches=matches, samples=total, precision=matches / total)
    table["precision"] = [scores.get(k, {}).get("precision", np.nan) for k in table.index]
    table.attrs.update(accuracy=sum(a == b for a, b in zip(truth, predicted)) / len(truth),
                       samples=len(truth), uncertain=predicted.count("Uncertain"),
                       classifier="Random Forest" if model else "Screening rules")
    image._validation = scores
    return table


def classify(image):
    """Predict on the 10 m map in bounded strips. Invalid features stay masked."""
    from .jobs import checkpoint

    model = image._classifier
    if model is None:
        raise ValueError("Train a Random Forest on this scene first.")
    result = np.full(image.shape[1:], np.nan, dtype="float32")
    codes = np.array([CLASSES.index(k) + 1 for k in model["forest"].classes_])
    for i in range(0, len(result), 32):
        checkpoint()
        rows = slice(i, i + 32)
        # Match the point inspector's band aliases and float64 index arithmetic.
        bands = {n.strip().lower(): a[rows].astype("float64", copy=False)
                 for n, a in zip(image.names, image._data)}
        spectrum = {name: next((bands[k] for k in aliases if k in bands), None)
                    for name, aliases in _BANDS.items()}
        if image._swir is not None:
            spectrum["swir"] = image._swir[rows].astype("float64", copy=False)
        features = np.stack(_features(spectrum, _indices(spectrum), model["features"]), axis=-1)
        valid = np.isfinite(features).all(axis=-1)
        if valid.any():
            scores = model["forest"].predict_proba(features[valid])
            result[rows][valid] = codes[scores.argmax(axis=1)]
    out = image.with_data(result, "land_cover", units="class code")
    out.label = "Random Forest · 10 m"
    out.tags.update(CLASS_CODES=", ".join(f"{i}={c}" for i, c in enumerate(CLASSES, 1)),
                    CLASSIFIER="Random Forest", TRAINING_COUNTS=str(model["counts"]), SEED=model["seed"])
    return out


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
        result.append('<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:3px 7px;'
                      'margin-top:4px;padding:3px 0;border-block:1px solid #b3cfcb">' + "".join(cells) + "</div>")
    result.append(_plot(spectrum))
    cover = report["land_cover"]
    if cover:
        hint = {"Uncertain": "Uncertain or mixed", "Built-up": "Possible built-up · also check bare soil"}
        label = cover if report["classifier"] == "Random Forest" else hint.get(cover, cover)
        idx = report["indices"]
        if (cover == "Uncertain" and (idx["IBI"] or 0) > 0 and (idx["NDBI"] or 0) > 0
                and idx["NDVI"] < 0.2 and idx["MNDWI"] < 0):
            label = "Uncertain · built-up or bare soil"
        result.append(f'<b>{report["classifier"]}</b> · {label}')
        score = report["validation"]
        if score:
            result.append(f'<br>Reference precision {score["precision"]:.0%} '
                          f'({score["matches"]}/{score["samples"]} for this class)')
        elif cover != "Uncertain":
            result.append("<br>Confidence unavailable · no class validation")
    return "".join(result) + "</div>"

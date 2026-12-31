"""GeoAstra enhances Sentinel-2 resolution and checks the estimated grid.

import GeoAstra as ga
m = ga.Map()
m
"""

from ._version import __version__
from .core import check, read_low_res, super_resolve
from .raster import Image, bands, image, open_image, show, to_numpy, _activate
from .vector import read_vector
from .validation import reduced_resolution, validate_reference


def super_resolution(
    area=None,
    center=(36.40, 74.55),
    zoom=12,
    source="open",
    project=None,
    model=None,
    folder="geoastra_output",
    *,
    method="refined",
    seed=42,
):
    """Open the map tool.

    area     a vector file, for example "my_area.shp" (you can also upload it or draw it on the map)
    center   (latitude, longitude) of the first view
    source   "open": free images without login. "earthengine": Google Earth Engine, needs project
    project  your Google Cloud project ID, only for Google Earth Engine
    model    your own model, a function (1, 4, 128, 128) -> (1, 4, 512, 512). Overrides method.
    method   "refined" (CPU), "cpu" (legacy bicubic), "opensr_balanced",
             "opensr" (AI fast) or "opensr_detail" (AI 100-step DDIM)
    seed     model sampling seed
    folder   the results are saved here
    """
    from .model import AI_MODES
    if method not in ("cpu", "refined", *AI_MODES):
        raise ValueError("Choose refined, cpu, opensr_balanced, opensr or opensr_detail.")
    from .app import GeoAstra
    from .sources import EarthEngine, OpenData

    try:  # Google Colab needs this before it can show the map
        from google.colab import output

        output.enable_custom_widget_manager()
        output.no_vertical_scroll()
    except (ImportError, AttributeError):
        pass
    if source == "open":
        images = OpenData()
    elif source == "earthengine":
        if not project:
            raise ValueError(
                'Google Earth Engine needs your project ID: super_resolution(source="earthengine", project="...")'
            )
        import ee

        ee.Authenticate()
        ee.Initialize(project=project)
        images = EarthEngine(ee)
    elif hasattr(source, "fetch") and hasattr(source, "find"):
        images = source  # your own source with find and fetch
    else:
        raise ValueError("Choose open, earthengine or a source with find and fetch.")
    m = GeoAstra(images, model=model, center=center, zoom=zoom, folder=folder, method=method, seed=seed)
    if area is not None:
        m.add_vector(area)
    return _activate(m)


def Map(center=(20.0, 0.0), zoom=2, **kwargs):
    """Open the compact world map. Pass a (latitude, longitude) centre and zoom to start locally."""
    return super_resolution(center=center, zoom=zoom, **kwargs)


def sharpen(image, output=None, model=None, *, method="refined", seed=42, encoding="auto", progress=None):
    """Write a checked GeoTIFF using CPU interpolation, OpenSR, or a custom model."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from .core import NAMES, SCALE, Affine, save_tif
    from .model import REFINED_MODES, resolve

    lr, crs, t = read_low_res(image, encoding=encoding)
    source = Path(image)
    output = output or str(source.with_name(source.stem + "_2_5m.tif"))
    target = Path(output)
    if target.resolve() == source.resolve() or (target.exists() and target.samefile(source)):
        raise ValueError("Choose a different path to protect the original image.")
    predictor, info = resolve(method, model, seed)
    hr = super_resolve(lr, predictor, seed=seed, progress=progress,
                       refine=model is None and method in REFINED_MODES)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "estimate.tif"
        save_tif(
            stage,
            hr,
            crs,
            t * Affine.scale(1 / SCALE),
            NAMES,
            {**info, "Encoding": encoding, "NOTE": "Estimated grid. Use native observations for measurements."},
            source_means=lr,
        )
        if not check(image, stage, encoding=encoding)["passed"]:
            raise ValueError("Output failed alignment, mask or reflectance checks.")
        stage.replace(target)
    return output


__all__ = [
    "Map",
    "Image", "bands", "image", "open_image", "show", "to_numpy",
    "super_resolution",
    "sharpen",
    "read_vector",
    "super_resolve",
    "check",
    "reduced_resolution",
    "validate_reference",
    "__version__",
]

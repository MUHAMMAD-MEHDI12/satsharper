"""SatSharper: sharper Sentinel-2 images, from 10 m to 2.5 m, without coding.

    import satsharper
    m = satsharper.super_resolution()
    m
"""
from ._version import __version__
from .core import check, read_low_res, super_resolve
from .vector import read_vector


def super_resolution(area=None, center=(36.40, 74.55), zoom=12, source="open", project=None, model=None, folder="satsharper_output"):
    """Open the map tool.

    area     a vector file, for example "my_area.shp" (you can also upload it or draw it on the map)
    center   (latitude, longitude) of the first view
    source   "open": free images without login. "earthengine": Google Earth Engine, needs project
    project  your Google Cloud project ID, only for Google Earth Engine
    model    your own model, a function (1, 4, 128, 128) -> (1, 4, 512, 512). Default: LDSR-S2 by ESA OpenSR
    folder   the results are saved here
    """
    from .app import SatSharper
    from .sources import EarthEngine, OpenData
    try:                                            # Google Colab needs this before it can show the map
        from google.colab import output
        output.enable_custom_widget_manager()
        output.no_vertical_scroll()
    except (ImportError, AttributeError):
        pass
    if source == "open":
        images = OpenData()
    elif source == "earthengine":
        if not project:
            raise ValueError('Google Earth Engine needs your project ID: super_resolution(source="earthengine", project="...")')
        import ee
        ee.Authenticate()
        ee.Initialize(project=project)
        images = EarthEngine(ee)
    else:
        images = source                             # your own source with find and fetch
    m = SatSharper(images, model=model, center=center, zoom=zoom, folder=folder)
    if area is not None:
        m.add_vector(area)
    return m


def sharpen(image, output=None, model=None):
    """One line, without the map: satsharper.sharpen("my_10m_image.tif") saves my_10m_image_2_5m.tif
    The image must be a 10 m Sentinel-2 GeoTIFF with 4 bands: red, green, blue, near-infrared."""
    import os
    from .core import NAMES, SCALE, Affine, save_tif
    from .model import load_model
    with open(image, "rb") as f:
        lr, crs, t = read_low_res(f.read())
    output = output or os.path.splitext(image)[0] + "_2_5m.tif"
    if os.path.abspath(output) == os.path.abspath(image):
        raise ValueError("Please choose a new name, so that your original image is not replaced.")
    hr = super_resolve(lr, model or load_model())
    save_tif(output, hr, crs, t * Affine.scale(1 / SCALE), NAMES, {"NOTE": "Detail finer than 10 m is estimated by AI (LDSR-S2)"})
    return output


__all__ = ["super_resolution", "sharpen", "read_vector", "super_resolve", "check", "__version__"]

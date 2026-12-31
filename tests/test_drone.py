"""Local RGB previews must never enter the four-band reconstruction path."""
import base64
from datetime import datetime, timezone
import io

import numpy as np
from PIL import Image
import pytest
import rasterio
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin

import geoastra as ga


def mosaic(path, *, alpha=False, crs=32643, size=96, dtype="uint8", empty=False):
    px = 0.05 if crs != 4326 else 0.0000005
    x, y = (74.3, 31.5) if crs == 4326 else (430000, 3485800)
    colors = [ColorInterp.red, ColorInterp.green, ColorInterp.blue]
    if alpha:
        colors.append(ColorInterp.alpha)
    with rasterio.open(path, "w", driver="GTiff", width=size, height=size // 2, crs=crs,
                       transform=from_origin(x, y, px, px), dtype=dtype, count=len(colors),
                       tiled=True, compress="deflate", nodata=None if alpha else 0) as f:
        f.colorinterp = colors
        for i, k in enumerate([180, 100, 30, 255][:len(colors)], 1):
            a = np.full(f.shape, 0 if empty else k * (100 if dtype == "uint16" else 1), dtype)
            a[:, :size // 4] = 0
            f.write(a, i)
    return path


def upload(m, path):
    content = path.read_bytes()
    m.up_img.value = (dict(name=path.name, type="image/tiff", content=memoryview(content),
                           size=len(content), last_modified=datetime.now(timezone.utc)),)


@pytest.mark.parametrize("alpha,crs,dtype", [(True, 32643, "uint8"), (False, 4326, "uint16"),
                                              (False, 32643, "uint8")])
def test_local_upload(tmp_path, alpha, crs, dtype):
    m = ga.Map(folder=tmp_path)
    path = mosaic(tmp_path / "drone.tif", alpha=alpha, crs=crs, dtype=dtype)
    upload(m, path)
    assert "Drone preview" in m._layers, m.msg.value
    layer = m._layers["Drone preview"]
    raw = base64.b64decode(layer.url.split(",")[1])
    image = np.array(Image.open(io.BytesIO(raw)).convert("RGBA"))
    assert image[20, 4, 3] == 0
    r, g, b, a = image[20, 55]
    assert r > g > b and a == 255
    assert m._now is None and m.go.layout.display == "none" and not m.up_img.value
    assert m.map.zoom > 17 and m.drone_path.layout.display != "none"
    m.opacity.value = 0.45
    assert layer.opacity == 0.45
    with pytest.raises(ValueError, match="display only"):
        m.run()
    m.clear()
    assert layer not in m.map.layers and m.go.layout.display == ""


def test_large_file_and_failed_load_keep_map(tmp_path):
    from test_detail import scene

    m = ga.Map(folder=tmp_path)
    path = mosaic(tmp_path / "campus 01.tif", size=4096)
    m.drone_path.value = f'"{path}"'
    m.drone_button.click()
    layer = m._layers["Drone preview"]
    assert max(Image.open(io.BytesIO(base64.b64decode(layer.url.split(",")[1]))).size) == 1536
    old = m.map.center
    upload(m, mosaic(tmp_path / "no_crs.tif", crs=None))
    assert "coordinate system" in m.msg.value and m.map.center == old and layer in m.map.layers
    src = tmp_path / "source.tif"
    scene(src)
    m.use_image(src)
    assert layer not in m.map.layers and m.go.layout.display == ""
    original = m._layers["10 m"]
    upload(m, mosaic(tmp_path / "empty.tif", empty=True))
    assert m._layers["10 m"] is original and "No visible" in m.msg.value
    with pytest.raises(ValueError):
        m.use_image(path)
    assert original in m.map.layers and m._now["title"] == src.name


def test_switch_from_drone_to_estimate(tmp_path):
    from test_detail import scene

    m = ga.Map(folder=tmp_path)
    path = mosaic(tmp_path / "rgbx.tif", alpha=True, size=160)
    with rasterio.open(path, "r+") as ds:
        ds.colorinterp = (*ds.colorinterp[:3], ColorInterp.undefined)
    upload(m, path)
    assert "Drone preview" in m._layers and m.inspect_button.disabled
    m.open_section("upload")
    m.drone_path.value = str(tmp_path / "missing.tif")
    m.drone_button.click()
    assert "file path" in m.local_status.value and "Drone preview" in m._layers
    source = tmp_path / "ten.tif"
    scene(source)
    upload(m, source)
    assert not m.inspect_button.disabled and "Drone preview" not in m._layers
    assert not m.local_status.value
    m.run(validate=False)
    assert m.audit["checks"]["passed"] and m.swipe.panes == ("ss_low", "ss_high")

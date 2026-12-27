# SatSharper

Makes Sentinel-2 satellite images sharper, from 10 m to 2.5 m, and keeps them on the same place on the map. No coding is needed.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MUHAMMAD-MEHDI12/satsharper/blob/main/SatSharper.ipynb)

## Use it

In Google Colab, first choose **Runtime > Change runtime type > T4 GPU**. Then:

```python
!pip install -q git+https://github.com/MUHAMMAD-MEHDI12/satsharper
```

```python
import satsharper

m = satsharper.super_resolution()
m
```

A map opens, with one panel on it. Click **SatSharper** to open or close the panel.

1. **Search** a place, or write latitude, longitude
2. **Draw** a box or a polygon, or **upload** a vector file, or type the centre and size
3. The clearest real Sentinel-2 image (10 m) comes to the map by itself. You can choose another date
4. Press **Make it sharper**
5. Move the **slider**: left is the original 10 m, right is the sharp 2.5 m
6. **Download** the original, the sharp GeoTIFF, a before and after picture, and a check report

## Vector files

Shapefile (select .shp, .shx, .dbf and .prj together, no zip needed), GeoJSON, TopoJSON, KML, KMZ, GeoPackage, GML, GPX, FlatGeobuf, MapInfo TAB and MIF, GeoParquet, CSV (latitude and longitude, or WKT), and a zip of any of these, or of a File Geodatabase.

If the file has only lines or points, the box around them is used.

## Use it with code

```python
m = satsharper.super_resolution(area="my_area.shp")
m.search("Attabad Lake")
m.set_box(36.32, 74.87, km=3)
m.find_images("2026-08-01", "2026-09-30", cloud=10)
m.run()
m.compare("Slider")                        # or "10 m", "2.5 m", "Hide"
m.files                                    # where the results are

satsharper.sharpen("my_10m_image.tif")     # one image, without the map
```

Google Earth Engine instead of the free source (`pip install earthengine-api` first):

```python
m = satsharper.super_resolution(source="earthengine", project="your-project-id")
```

## What is real, and what is AI

- The average of every 4 x 4 block of new pixels is the value that the satellite measured. The tool checks this every time.
- The detail inside each 10 m pixel is estimated by AI. It can be wrong.
- Use the new image to look and to map. Use the original 10 m image for measurements.

## Limits

- Works only with 10 m Sentinel-2 images (red, green, blue, near-infrared)
- Each side of the area must be under 10 km
- Without a GPU it works, but it is slow
- This is a demo for research and learning

## Make a new version

1. Change the code in the `satsharper` folder. The screen is in `app.py`, the image work in `core.py`, the file types in `vector.py`, the image sources in `sources.py`, the AI model in `model.py`
2. Run `pytest` to check that nothing broke
3. Raise the number in `satsharper/_version.py`, for example from 0.1.0 to 0.2.0, and write one line in `CHANGELOG.md`
4. Commit to GitHub

A new Colab session gets the newest version by itself. On a computer, run `pip install -U git+https://github.com/MUHAMMAD-MEHDI12/satsharper`. Without a higher number, pip keeps the old version.

## Credits

- AI model: LDSR-S2 by [ESA OpenSR](https://github.com/ESAOpenSR/opensr-model), MIT License. Paper: Donike et al. (2025), IEEE JSTARS, [doi:10.1109/JSTARS.2025.3542220](https://doi.org/10.1109/JSTARS.2025.3542220)
- Data: contains modified Copernicus Sentinel-2 data, from Microsoft Planetary Computer or Google Earth Engine
- Place search: OpenStreetMap contributors. Basemaps: Esri
- Tool made by Muhammad Mehdi, GeoScape Analytics Lab (GSAL), Institute of Geography, University of the Punjab

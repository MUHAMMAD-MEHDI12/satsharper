# GeoAstra

Compare before-and-after disaster imagery and explore Sentinel-2 surface reflectance in Jupyter, VS Code or Colab. Compare the original 10 m pixels with a 2.5 m estimate or a verified 1 m grid. Click a pixel to see its reflectance, spectrum and land-cover indicators.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MUHAMMAD-MEHDI12/satsharper/blob/main/GeoAstra.ipynb)

**The 2.5 m spacing describes the output grid.** Interpolation and generative AI both estimate detail. Use the 10 m observations for quantitative analysis unless an independent reference supports your specific application.

## Start on a CPU

Open the notebook above and run the first two code cells. In a local notebook with Python 3.10 or newer, install GeoAstra directly from the main branch. The URL uses the GitHub repository ID and works without Git installed.

```python
%pip install -U "GeoAstra @ https://api.github.com/repositories/1514165302/zipball/main"
```

```python
import GeoAstra

m = GeoAstra.Map()
m
```

Run the import cell in every new kernel. If you used `import GeoAstra as ga`, call `ga.find_events()` or run `import GeoAstra` to use the full name. The lowercase import `import geoastra as ga` also works. Older notebooks can keep `import satsharper as ss`. New runs save to `geoastra_output/` by default. Pass `folder=` to choose another directory. The CPU installation requires neither PyTorch nor a model download. Restart an existing kernel after upgrading.

1. Use **Search** at the top left to find a place or coordinates. Zoom in and draw a rectangle or polygon. A pin sets the centre for a box.
2. Open **Tools** with the wrench at the top right. Select **Upload boundary** for a GeoPackage, GeoJSON or GeoParquet file. To process an image you already have, choose **Local GeoTIFF**.
3. Use **Sentinel-2 scenes** to set inclusive UTC dates and a quality limit. To set dates before drawing, turn off automatic search under **Area of interest**.
4. Click the stacked **Layers** icon for basemaps, boundary visibility and opacity. **Inspect** reads the visible side at a clicked point. Read the label to distinguish measured reflectance from the estimate.
5. Select **Create 2.5 m estimate**. The slider labels follow the divider. **Before** shows the original 10 m pixels on the left. **After** shows the estimated grid on the right.
6. Select **Verify** to recheck the saved GeoTIFFs. Open **Reference** to upload a separate, aligned 2.5 m RGB-NIR GeoTIFF for a quantitative comparison.
7. Select **2.5 m ZIP** for the estimate and reports. Files also remain in `m.files`. **Reset** clears map state and the scene cache while keeping exports on disk.

For a separate 1 m GeoTIFF, select **Export 1 m grid** in Tools after loading the 10 m image. The slider opens automatically. With both outputs available, choose **1 m** or **2.5 m** beside **After** to change the right side.

The default map opens at world extent. To start in Lahore use `GeoAstra.Map(center=(31.505, 74.295), zoom=14)`.

## Keep the 10 m measurements on a 1 m grid

| Option in Tools | Result | What the check tells you |
| --- | --- | --- |
| **Create 2.5 m estimate** | Uses CPU interpolation or OpenSR to estimate a 4 × 4 block per original pixel | The grid, mask and block averages agree within tolerance. Independent imagery is needed to assess fine detail. |
| **Export 1 m grid** | Copies each 10 m value into a 10 × 10 block using nearest neighbour | Each stored sample and mask matches the source. Ground detail remains at 10 m. |

The 1 m option is useful when a GIS workflow needs a finer grid aligned to the original extent. Each group of 100 cells represents **one observation**. Do not count them as 100 independent samples or use the smaller cells to claim new buildings or more precise flood boundaries.

```python
# After loading an image on m, even if the 2.5 m slider is active
grid = m.export_1m()
print(grid)
print(m.grid_1m_checks)
m.compare("Slider", right="1 m")
m
```

Choose **Show cells** to zoom in. Drag the divider to see a 10 m square on the left and the corresponding 100 smaller squares on the right. Both sides show the same acquisition and the same colours. **Hide cells** removes the outlines. At zoom levels below 20 the outlines disappear to keep the map readable. Choose the bottom **1 m** button to fill the view with that layer. To switch back to the estimate, use `m.compare("Slider", right="2.5 m")` after creating it.

The map copies the calibrated, masked **10 m original**. It always starts from that image, including when you have already made a 2.5 m estimate. Your 2.5 m ZIP and slider remain available. The separate GeoTIFF path is in `m.grid_1m`. Reopen **Tools** for the **Save GeoTIFF** link. With the exporting map active, `GeoAstra.show(m.grid_1m)` returns to its slider. The display reuses the identical original preview at a bounded size. Clicking the right side reads the corresponding cell of the verified file. The button works in the background and supports **Stop**. In a notebook you can also use `m.export_1m(interactive=True)` followed by `await m.wait()`.

To preserve raw file values, including valid zeros, supply the original GeoTIFF directly. This bypasses map calibration and masking.

```python
import GeoAstra

path = GeoAstra.export_1m("scene_10m.tif")
report = GeoAstra.verify_1m("scene_10m.tif", path)
print(report["passed"], report["value_mismatches"], report["mask_mismatches"])
```

Use a north-up, 10 m raster in a projected CRS with metre units, up to 1,000 × 1,000 source pixels. Choose a fresh output name with `output=` if needed. The exporter reads back the staged file and checks every cell in tiles before saving. It also checks the CRS, extent, transform, band order, data types, units, scales, offsets and NoData. The output tags record both grid spacings and the method.

Large outputs have 100 times as many cells. Read a subset with `GeoAstra.open_image(path, window=rasterio.windows.Window(0, 0, 500, 500))` after importing Rasterio.

## Disaster images, before and after

Open the **triangle** at the top right. Type `Pakistan`, choose **Flood**, then press Enter or **Find**. The map opens a village in Sindh at 26.507831° N, 67.675129° E. Move the divider across the fields to see the difference between **28 April** and **3 September 2022**. Choose **Sindh · Canal** for a second comparison. **Recenter** returns to the selected site.

- **Hide panels** at the far right or **H** with the map focused hides the controls while keeping the dates and divider. Repeat to restore them. The **−** buttons collapse the search and comparison panels separately. Use the triangle or **+** to reopen them.
- Drag the divider or focus it and use **←**, **→**, **Home** and **End**. **Before** and **After** show one date at a time. Selectors show acquisition date, ground sample distance and cloud percentage. Unavailable actions are disabled.
- **Show all** maps just the matching events. **Older** and **Newer** stay within those results. **Clear** resets country, hazard and dates. **Close** removes disaster layers and restores any Sentinel-2 comparison.
- The Maxar archive opens first. In a running notebook, newer Vantor entries load in the background. If a small TIFF overview is available, **Preview** appears while the full view loads. **Download** becomes available when loading finishes. It saves independent RGB GeoTIFFs for the current view and a source record. Pixel spacing can differ between dates. Large exports are limited to 6,000 pixels per side.
- On a named country search, incidental coverage of a neighbouring event is excluded. Images and exports are masked to the bundled Natural Earth outline. Its generalized borders are approximate. Zoom in to level 14 or closer to load new areas.

```python
import GeoAstra

m = GeoAstra.Map()
m.events.search("Pakistan", "Flood")
m
```

For a table, use `GeoAstra.find_events("Pakistan", "Flood")`. Open a known collection with `m.events.open("pakistan-flooding22")`. Locations passed as `at=(longitude, latitude)` must have coverage.

### Interpreting the comparison

A disaster label describes a collection. Visibility of floodwater varies with place and acquisition time. The two Sindh views were selected by visually comparing the RGB scenes. They are examples, not a validated flood extent. [UNOSAT's regional assessment](https://unosat.org/products/3352) provides independent context for early September 2022.

| View | Before · 2022-04-28 | After · 2022-09-03 |
| --- | --- | --- |
| Sindh · Village | 1040010076369100 | 10300100D9410100 |
| Sindh · Canal | 1040010076369100 | 10300100D9316B00 |

Both dates must cover the map centre. Gaps are grey, and missing coverage clears the old comparison. If the collection covers only one phase, the map identifies it and labels different dates **Earlier** and **Later**. For events with only a month, the first of that month divides the phases.

[Maxar Open Data](https://registry.opendata.aws/maxar-open-data/) and [Vantor Open Data](https://registry.opendata.aws/vantor-open-data/) provide RGB imagery for selected events. Credit the provider and follow [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). RGB values are unsuitable as a reflectance reference in **Verify**. The bundled Pakistan index contains metadata only, derived from [opengeos/maxar-open-data](https://github.com/opengeos/maxar-open-data). Regenerate it with `python scripts/build_pakistan_index.py`.

## Inspect a pixel

Click **Inspect**, then click inside the image. The first row of numbers comes from the side you clicked. On a Sentinel-2 comparison map the spectral graph, indices and screening rules use the original measurements, even on the estimated side. The graph shows reflectance in band order. Its horizontal spacing is categorical.

| Indicator | Calculation | Interpretation |
| --- | --- | --- |
| NDVI | (NIR − red) / (NIR + red) | Greenness |
| NDWI | (green − NIR) / (green + NIR) | Possible open water |
| NDBI | (SWIR − NIR) / (SWIR + NIR) | Possible built-up surfaces, with bare-soil confusion |

Sentinel-2 scenes request B11 (shortwave infrared) separately in the notebook. Its native 20 m observations are aligned to the 10 m grid by nearest neighbour and masked with the scene. The four reconstruction bands and the TIFF outputs are unchanged. If B11 is missing, loading or masked, NDBI is unavailable. The remaining bands still work. Standalone rasters need named bands and reflectance units to show a spectrum. Local four-band files have no SWIR, and RGB disaster imagery has no NIR. The inspector skips missing or negative input reflectances and zero denominators for the corresponding index.

```python
# Use a point within your loaded scene. Here the example is in Lahore.
pixel = m.inspect(31.505, 74.295, side="original")
print(pixel["values"], pixel["spectrum"])
print(pixel["indices"], pixel["land_cover"], pixel["validation"])
# When the optional band is available, access its aligned array separately.
swir = m.image("swir").to_numpy("swir")
```

**Cover estimates are exploratory.** With valid NDVI and NDWI the rules indicate water for NDWI > 0.15 and NDVI ≤ 0, vegetation for NDVI ≥ 0.35, or possible built-up for NDBI ≥ 0.10, NDVI < 0.20 and NDWI < 0. Other combinations remain uncertain. Bright soil, cloud, shadows and mixed pixels can mislead the rules. A single click cannot establish a building footprint or flooding.

### Check a class against reference points

Use independent, representative observations from the same area and time. Supply a GeoDataFrame with a CRS and one point per original pixel. The label column accepts `Water`, `Vegetation`, `Built-up` and `Other`. Reserve these points for evaluation, separate from any used to tune thresholds. Avoid spatial clusters and multiple samples from the same 20 m SWIR footprint.

```python
import geopandas as gpd

points = gpd.read_file("reference_points.gpkg")
m.validate_land_cover(points, column="class")
```

The table shows predictions by row and reference labels by column. The inspector reports **class precision** as the number of correct reference matches divided by all samples predicted in that class. It displays the sample count. Precision on this sample does not give a probability for an individual pixel. A class with no validation examples has no score. Switching scenes clears the results.

## Work with the displayed pixels

Use **Inspect** and click inside the image. On a split map the divider chooses the side. The readout gives coordinates, acquisition date when available, and the band values. Transparent gaps have no data. A quick preview must finish loading before you can inspect it.

```python
# Run after loading imagery on m.
GeoAstra.show()             # display the active map in a notebook cell
```

```python
import numpy as np

img = GeoAstra.image()      # use m.image("original") for large 1 m grids
red = img.to_numpy("red")  # one band as a 2D array
print(np.nanmean(red))
GeoAstra.bands()            # pandas table with names, units, valid counts and statistics
```

The active view is the last map created or shown, or the last raster opened or shown. For several maps, call `m.image()` or `m.bands()` explicitly. A slider defaults to its right side. Use `m.image("left")` or `m.image("right")` for a specific date. A single date uses the left slot. **Before** and **After** refer to event timing. Two dates in the same phase are labelled **Earlier** and **Later**.

- `np.asarray(img)` exposes the array in **band, row, column** order. `img.to_numpy()` returns a copy. Select a band by name or by its 1-based number. Missing data are `NaN`. Use `np.nanmean` and other NaN-aware functions.
- `img.sample(latitude, longitude)` returns a dictionary of band values. `img.sample_points(points)` returns a copy of a GeoPandas point GeoDataFrame with new band columns. Keep the input CRS defined. `m.add_vector(gdf)` accepts GeoDataFrames and GeoSeries as areas.
- `GeoAstra.open_image("scene.tif")` also accepts an open Rasterio dataset. It reads masks, scales and offsets from the file. Untagged values stay in file units. Use `window=rasterio.windows.Window(x, y, width, height)` for large rasters. Each read is limited to 64 million band samples.
- `GeoAstra.show(img, band="red")` displays one band. `img.add_to(other_map)` adds a display overlay to an ipyleaflet, geemap or leafmap widget. Use the ipyleaflet backend. The overlay is rendered locally and requires no Earth Engine upload.

**Numeric example for an original Sentinel-2 image** with red and near-infrared bands. Keep the transform and CRS when you save a computed layer.

```python
import numpy as np

src = m.image("original")
red, nir = src.to_numpy("red"), src.to_numpy("nir")
ndvi = (nir - red) / (nir + red)
result = src.with_data(ndvi, "NDVI", units="unitless")
result.to_geotiff("ndvi.tif")
result.show()
```

Maxar and Vantor disaster views expose resampled RGB levels before web compression. Display colours can vary with rendering. Use **Download** and open the GeoTIFF to work on the exported grid. These images have no NIR band. RGB levels cannot provide NDVI or establish flood extent. For a Sentinel-2 estimate the inspector reads one pixel of the saved 2.5 m grid, with scaling applied.

## Choose image dates

Open **Disaster images → Image dates** and set **From** and **To**, or edit the dates in this example. Both endpoints are included. Leaving one blank gives an open-ended range.

```python
import GeoAstra

m = GeoAstra.Map()
m.events.search("Nepal", "Flood", start="2026-02-01", end="2026-09-18")
m
```

```python
# Optional in Jupyter. Wait for the current map jobs before reading values.
await m.wait()
m.bands()
```

The table from `GeoAstra.find_events("Nepal", "Flood", start="2026-02-01", end="2026-09-18")` lists collections whose **image time spans** overlap the range. The event date is separate. A collection can have gaps. The map checks actual acquisition dates and coverage at its centre. Narrowing the range can leave one image or none.

**When a connection is slow**, use **Stop** below the map or `m.cancel()`, then try again. Old results cannot replace a newer selection. A network read already in progress can still finish in the background. **Reset** releases cached image views and keeps saved exports. Notebook button actions run searches, downloads and reconstruction in background jobs. Python scripts can use synchronous `m.find_images(...)` and `m.run()`. In Jupyter pass `interactive=True` to these methods for background operation. For catalogue tables use `await GeoAstra.find_events_async("Nepal", "Flood")` or `GeoAstra.find_events(live=False)` to skip a network refresh. Check `table.attrs["catalog_note"]` for service issues.

## Choose a method

| Method | How it works | Requirements |
| --- | --- | --- |
| CPU · Bicubic | Cubic interpolation in strips, followed by a correction to preserve source block means. Near missing data the parent value is replicated. | Default, deterministic, no weights |
| AI · OpenSR | LDSR-S2, three DPM-Solver++ steps, back projection, overlapping 128 × 128 tiles and weighted blending. Fine texture can be invented. | Python 3.12+, optional AI extra, CUDA when available or slower CPU inference |
| Custom | Supply a callable via `model=` that maps a float32 Torch tensor of shape (1, 4, 128, 128) to (1, 4, 512, 512). | PyTorch and your own model |

**Upgrading from 0.2** changes the default to constrained bicubic. To use OpenSR, install its dependencies and select the AI method explicitly.

```python
%pip install -q "GeoAstra[ai] @ https://api.github.com/repositories/1514165302/zipball/main"
```

```python
m = GeoAstra.Map(method="opensr", seed=42)
m
```

The first AI run verifies and caches a 1.13 GB checkpoint. The model is never silently substituted. Different devices or library versions can produce different results. The optional five-run spread layer summarizes stochastic variation across seeds 100 through 104. It cannot detect systematic bias.

## Work with code

```python
m = GeoAstra.Map()
m.set_box(31.505, 74.295, km=2)
m.find_images("2025-11-01", "2025-11-10", cloud=10)
paths = m.run(validate=True)
print(paths["zip"], m.audit["checks"])
m.compare("Slider")  # also "10 m", "2.5 m" and "Hide"
m
```

To process a local file without a map or network connection, use

```python
import GeoAstra

output = GeoAstra.sharpen("scene_10m.tif", method="cpu", encoding="auto")
print(GeoAstra.check("scene_10m.tif", output))
```

### Inputs and quality masks

- Supply exactly four north-up 10 m bands in red, green, blue and near-infrared order (B04, B03, B02, B08). Use a projected CRS in metres. Each side can be up to 1,000 source pixels, including grid alignment. The map uses latitude, longitude and GeoJSON uses longitude, latitude.
- For local GeoTIFFs, **auto** applies embedded scales and offsets first. Otherwise integers mean reflectance × 10,000 and floats mean reflectance. Use `encoding="scaled"`, `"reflectance"` or `"offset"` to override. The last option applies (DN − 1000) / 10000 only for raw files whose metadata specifies that correction. Mask local clouds yourself. Verify unlabeled band order before use.
- The free source searches up to 40 Microsoft Planetary Computer L2A candidates, reads product-specific offsets and quantification, and screens SCL classes 0, 1, 3, 8, 9 and 10. Snow and ice are retained. Scene ranking is approximate and residual clouds can remain.
- Google Earth Engine uses the already harmonized collection with SCL and Cloud Score+ at cs_cdf ≥ 0.6. Install the `earthengine` extra and use `GeoAstra.Map(source="earthengine", project="your-project-id")`. The two providers can produce different masks.
- Missing or nonpositive values in any band exclude the entire pixel. This can underrepresent very dark surfaces, including water. The exported source is the masked, scaled crop. The map keeps cells centred inside the polygon, excluding holes.
- Vector input supports GeoJSON, GeoPackage, KML/KMZ, shapefile with sidecars, GML, GPX, FlatGeobuf, MapInfo, CSV, ZIP and other GDAL-supported formats. GeoParquet is included in the standard install and accepts `.parquet`, `.geoparquet` and `.pq`. A GeoPackage with multiple spatial layers combines their geometries. Export a single layer first if you want only that boundary. Points and lines use a box. A single point prompts for a side length.

### Verify the result

**Verify → Checks** reads the exported raster pair again, verifies the file fingerprints, and compares grid alignment, mask agreement and block means. A modified file is flagged even if its average reflectance remains identical. A failed check disables the download until the files pass or you run a new estimate.

**Verify → Reference** calculates MAE, RMSE, signed bias and coverage using pixels valid in all four bands. Use surface reflectance or embedded file scales by default. For integer reference data scaled by 10,000 with no metadata, select **Untagged DN ÷ 10,000**. Supply correctly masked data acquired close to the original scene date. Matching grids alone cannot establish that the scene is independent or temporally comparable.

The comparison adds per-band statistics to `run.json` and a georeferenced mean absolute error raster named `reference_error.tif` to the ZIP. The reference image itself stays out of the ZIP. A new successful comparison replaces the previous one for that run.

```python
checks = m.verify()
comparison = m.verify("independent_reference.tif")
print(comparison["reference"])
```

### Interpret an export

The ZIP contains two four-band GeoTIFFs, a paired preview, a text report, `run.json`, and the boundary and spread layer when applicable. GeoTIFF values are uint16 with scale 0.0001 and zero reserved for missing imagery. Both previews use the source colour stretch and can be downsampled. The exported grids retain their full dimensions.

- **Consistency** checks the CRS, transform, fourfold grid dimensions, validity masks and 4 × 4 means after writing. Maximum allowed absolute difference is 0.000101 reflectance. Passing is expected by construction and cannot establish fine-resolution accuracy.
- **Reduced-resolution test** averages complete source blocks to 40 m and predicts the known 10 m pixels. It compares the selected method with nearest neighbour and ordinary bicubic on identical valid pixels. This test is enabled by default for CPU and optional for AI.
- **Independent comparison** requires separately acquired, co-registered 2.5 m RGB-NIR surface reflectance with comparable spectral response, time and masks. Check these assumptions yourself. The function rejects grid mismatches. It reports common coverage, MAE, RMSE, bias and per-band RMSE, with an optional spatial error map.

```python
metrics = GeoAstra.validate_reference(
    paths["sharp"], "independent_reference.tif", error_map="absolute_error.tif"
)
print(metrics)
```

For an untagged reference stored as reflectance × 10,000 pass `reference_scale=0.0001`. Use geographically independent sites, seasons and land-cover types before claiming performance beyond an individual scene.

## Reproducible Lahore example

One Sentinel-2B L2A crop acquired on 2 November 2025, tile 43RDQ, processing baseline 05.11. The full projected crop in EPSG:32643 is 250 × 269 pixels. The 40 m to 10 m experiment evaluated 66,464 pixels after excluding incomplete edge blocks.

| Reconstruction | MAE | RMSE |
| --- | ---: | ---: |
| Nearest neighbour | 0.01085 | 0.01604 |
| Ordinary bicubic | 0.01006 | 0.01460 |
| GeoAstra CPU | 0.00970 | 0.01419 |
| OpenSR, seed 42 | 0.01284 | 0.01793 |

Errors are in reflectance units across all four bands. This one-scene result gives no independent evidence of accuracy at 2.5 m. The simplified box averaging also differs from a real instrument response.

After installing the package, run [examples/lahore.py](examples/lahore.py) from a checkout to reproduce the CPU comparison. Add `--ai` with the AI extra installed for the OpenSR row. The script fetches the exact STAC item and uses the rectangular native window before any optional polygon clipping.

## Development and attribution

Run `python -m pip install -e ".[test]"` and `python -m pytest -q`. Torch-specific tests skip when PyTorch is absent. The offline suite uses controlled inputs. The Lahore example requires a network connection.

Created by Muhammad Mehdi, GeoScape Analytics Lab, Institute of Geography, University of the Punjab. MIT license.

- [ESA OpenSR](https://github.com/ESAOpenSR/opensr-model) and [Donike et al. (2025)](https://doi.org/10.1109/JSTARS.2025.3542220)
- Modified Copernicus Sentinel-2 data via [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a) or [Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED)
- OpenStreetMap contributors for search, Esri and its providers for basemaps, ipyleaflet and ipywidgets for notebook interaction

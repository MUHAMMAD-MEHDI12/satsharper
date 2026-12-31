# Changes

## 0.14.0

- CPU · Refined is the new default in Map and sharpen. It back-projects the signed reconstruction residual before imposing source block means. Use method="cpu" for the previous deterministic result.
- AI · Balanced uses the pretrained OpenSR Fast prediction with a contrast-limited contribution to the refined grid. Its extra detail is estimated. Fast and Detail keep their previous sampling settings.
- The optional 40 m to 10 m comparison reports the constrained bicubic score and flags when the selected method has higher error. Added a fixed-window evaluation script and regression tests for masked boundaries and AI blending.

## 0.13.0

- Focus the map and starter notebook on Sentinel-2 reconstruction. Open **Enhance** to find scenes, read a GeoTIFF, compare estimates and verify exports. The land-cover training panel is gone. Existing Python classifiers remain available.
- Remove the disaster viewer, catalogue assets, background refresh, example cells and the `m.events`, `find_events` and `find_events_async` interfaces. The previous viewer is preserved on the `drone-preview` branch for older notebooks.
- Keep the current image on a failed local import. Preview RGB and RGBA orthomosaics from a local path or small upload. The model only accepts 10 m RGB-NIR inputs.

## 0.12.2

- The disaster panel flags two pre-event or two post-event dates, offers full-view date switching and compares RGB values where both previews have coverage.
- Local GeoTIFF can preview a georeferenced RGB or RGBA drone mosaic by path without transferring the entire file through the notebook. Failed reads keep the current image. A drone preview cannot enter Sentinel-2 reconstruction.

## 0.12.1

- Limit temporary CPU memory by processing autoencoder attention in groups of 512 queries while retaining the full tile for each group.
- Added an AI setup option to the main notebook, Windows and VS Code instructions and guidance for selecting a compatible kernel. Both notebooks now install from main.
- The first model download and verification can be cancelled between chunks. The map explains the one-time download and how to enable AI in the active environment.

## 0.12.0

- Added a 100-step DDIM option and a Knoxville notebook alongside the existing three-step OpenSR and CPU presets. Both AI options reuse one verified checkpoint.
- Added a lossless detail view to Inspect and a shared, per-band RGB stretch. Small overlays use lossless WebP.
- Balanced rounding preserves source block sums on the native integer scale. Local files can differ from 10 m by up to 1 mm per pixel. The original affine transform is retained.

## 0.11.0

- Removed the 1 m grid controls, export and verification functions. Existing files stay on disk. The slider compares original 10 m observations with the 2.5 m estimate.
- Search Maxar and Vantor locally by provider, country, hazard and image dates. Select an event to load imagery and go back to the filtered list without losing the search.
- Added BSI, MNDWI and IBI to the original reflectance inspector. Weak built-up signals can also indicate bare ground.
- Train a CPU Random Forest with labelled points and check it with a separate file. Inspect the confusion matrix and export a 10 m class map.

## 0.10.0

- Added a basemap slider for the verified 1 m grid. Switch the right side between 1 m and 2.5 m and use **Show cells** to see the grid spacing. The 1 m display preserves the original 10 m measurements.
- Added a spectral graph, NDVI, NDWI, NDBI and tentative cover estimates to **Inspect**. Sentinel-2 B11 loads independently of the visible image. New Python methods include `m.inspect()`, `m.image("swir")` and `m.validate_land_cover()`.
- Display class precision and reference counts only after validation with labelled points. The map uses original measurements for the indices on either side.

## 0.9.0

- Added a separate, CPU-based 1 m grid export from 10 m data. It repeats each sample and mask 100 times without inferring finer spatial detail. The existing 2.5 m CPU and OpenSR modes remain available.
- Added `GeoAstra.export_1m()`, `GeoAstra.verify_1m()` and `m.export_1m()`. The map button runs in the background. A full check of the saved values, masks and grid must pass before the file is published.

## 0.8.0

- Added `GeoAstra.show()`, `image()`, `bands()`, `to_numpy()` and `open_image()`. Read and write georeferenced arrays, sample GeoPandas points and display layers in geemap and leafmap widgets.
- Added inclusive disaster acquisition dates, a live Nepal example and a click inspector for either side of a comparison. The inspector labels RGB levels, measured reflectance and estimated pixels.
- Moved interactive searches, scene reads, exports and reconstruction into bounded background jobs. Added Stop, timeouts and checks against stale results. Limit cached previews and close replaced layers.

## 0.7.0

- SatSharper is now **GeoAstra**. Use `import GeoAstra as ga` or `import geoastra as ga`. The previous top-level import still works.
- Updated the map, notebook, reports, package metadata and examples. New runs default to `geoastra_output/`. Existing exports stay where they are.
- Reference checks recognize both names. Verified OpenSR weights in the old cache are reused.

## 0.6.0

- Pakistan flood searches open two visually reviewed Sindh viewpoints. A named country excludes incidental coverage of neighbouring events and clips previews, outlines and GeoTIFFs.
- Require centre coverage for comparison dates. Clear stale layers outside coverage and keep the basemap out of imagery gaps.
- Indexed all 2,549 Pakistan footprints locally. Read dates concurrently, show a provisional overview on slower links and reuse recent views. Large downloads limit simultaneous reads.
- Added panel minimization, Hide panels (H), Recenter and Clear. Corrected filtered navigation, marker selection, date selection and keyboard operation. Idle maps no longer poll layout every animation frame.

## 0.5.1

- One slider for the whole map. The slider of the map library could leave extra lines in VS Code, so SatSharper now has its own. Its labels are at the bottom.
- Disaster images open closer and sharper, at a place with clear images. For the new Vantor images, the cloud is checked at the place itself.
- The Nepal flood of August 2026 opens in the Bhote Koshi and Trishuli valley.
- New requirement: anywidget.

## 0.5.0

- Added disaster images: free pictures of about 0.3 to 1 m from Maxar Open Data (2015 to 2025) and Vantor Open Data (2026 onwards).
- Search a country, a place or a hazard, for example nepal, derna or nepal flood. Events are listed newest first, and small spelling mistakes are understood.
- The newest event opens by itself with the last clear image before it and the first clear image after it, on a slider with the real dates. The images follow the map when you drag or zoom.
- Download saves the view as GeoTIFF files with the source and licence. Added find_events() for a table.

## 0.4.0

- Added a compact world map with search, drawing, layers and tools. Existing local centres and the super_resolution entry point remain available.
- Added moving Before and After labels, and labeled the paired PNG.
- Made boundary upload directly available from the wrench. GeoPackage, GeoJSON and GeoParquet work with the standard installation.
- Added Verify for rechecking the GeoTIFFs and detecting edited exports. The Reference tab accepts a matching independent raster and saves error statistics and an error map with the download.

## 0.3.0
- CPU interpolation now runs without Torch. OpenSR is opt-in with the ai extra on Python 3.12+.
- Added Map, inspection, opacity, scene caching, progress, local value encodings and ZIP manifests.
- Added per-product calibration, cloud and polygon masks, stricter grids and disk checks.
- Added reduced-scale comparisons, independent reference metrics and the Lahore example.
- Reduced tile memory and preview size. Avoided duplicate slider layers.

## 0.2.0
- Everything is on the map now, in a panel that opens and closes
- Draw or upload an area, and the real 10 m satellite image comes to the map by itself
- Slider to compare 10 m and 2.5 m on the map
- New basemaps, because OpenStreetMap blocks its tiles in Colab
- The panel is easy to read in dark mode

## 0.1.0
- First version: map with search, all common vector files, free Sentinel-2 images, 10 m to 2.5 m, check report, before and after on the map

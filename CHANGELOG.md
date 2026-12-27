# Changes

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

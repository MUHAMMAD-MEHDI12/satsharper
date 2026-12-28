"""Read an area from almost any vector file."""

import io, json, os, tempfile, zipfile

SIDE = (
    ".shx",
    ".dbf",
    ".prj",
    ".cpg",
    ".sbn",
    ".sbx",
    ".qix",
    ".qmd",
    ".dat",
    ".map",
    ".id",
    ".ind",
    ".mid",
    ".xsd",
    ".gfs",
    ".xml",
)
MAIN = (
    ".shp",
    ".gpkg",
    ".geojson",
    ".topojson",
    ".json",
    ".kml",
    ".gml",
    ".gpx",
    ".fgb",
    ".tab",
    ".mif",
    ".parquet",
    ".geoparquet",
    ".pq",
    ".csv",
)
ACCEPT = ",".join(MAIN + (".kmz", ".zip") + SIDE)
HELP = "Shapefile, GeoJSON, TopoJSON, KML, KMZ, GeoPackage, GML, GPX, FlatGeobuf, MapInfo, GeoParquet, CSV, or a zip"


def read_vector(files, crs=None):
    """files: a path ("area.shp"), or uploaded files as {name: bytes}. Gives all shapes in latitude and longitude.
    crs: only needed when the file itself does not say its coordinate system, for example "EPSG:32643"."""
    import geopandas as gpd

    if isinstance(files, gpd.GeoSeries):
        files = gpd.GeoDataFrame(geometry=files)
    if isinstance(files, gpd.GeoDataFrame):
        return _to_lonlat(files.copy(), crs, "GeoDataFrame")
    if not isinstance(files, dict):
        path = os.path.expanduser(os.fspath(files))
        if not os.path.exists(path):
            raise ValueError(f"I cannot find this file: {path}")
        if not path.lower().endswith((".kmz", ".zip")):
            return _to_lonlat(_read(path), crs, path)
        with open(path, "rb") as f:
            files = {os.path.basename(path): f.read()}
    with tempfile.TemporaryDirectory() as d:
        for name, data in files.items():
            name = os.path.basename(name.replace("\\", "/"))
            if name.lower().endswith((".zip", ".kmz")):
                try:
                    with zipfile.ZipFile(io.BytesIO(data)) as z:
                        z.extractall(os.path.join(d, name + "_files"))
                except zipfile.BadZipFile:
                    raise ValueError(f"{name} is damaged. Please make the zip again.") from None
            else:
                with open(os.path.join(d, name), "wb") as f:
                    f.write(data)
        found = []
        for root, dirs, names in os.walk(d):
            for x in list(dirs):
                if x.lower().endswith(".gdb"):
                    found.append((0, os.path.join(root, x)))
                    dirs.remove(x)
                elif x.startswith(("__MACOSX", ".")):
                    dirs.remove(x)
            found += [
                (MAIN.index(os.path.splitext(n.lower())[1]), os.path.join(root, n))
                for n in names
                if os.path.splitext(n.lower())[1] in MAIN and not n.startswith(".")
            ]
        if not found:
            if any(n.lower().endswith(SIDE) for n in files):
                raise ValueError(
                    "The .shp file is missing. Please select all files of the shapefile together: .shp, .shx, .dbf, .prj."
                )
            raise ValueError(f"I cannot read this file type. Please use: {HELP}.")
        found.sort()
        same = [p for k, p in found if k == found[0][0]]
        if len(same) > 1:
            raise ValueError(
                "There is more than one map file: "
                + ", ".join(os.path.basename(p) for p in same[:5])
                + ". Please upload one at a time."
            )
        return _to_lonlat(_read(same[0]), crs, same[0])


def _read(path):
    import geopandas as gpd
    import pandas as pd

    ext = os.path.splitext(path.lower())[1]
    try:
        if ext == ".csv":
            return _read_csv(path)
        if ext in (".parquet", ".geoparquet", ".pq"):
            return gpd.read_parquet(path)
        import pyogrio

        if ext == ".shp":
            pyogrio.set_gdal_config_options({"SHAPE_RESTORE_SHX": "YES"})
            with open(
                path, "rb"
            ) as f:  # read a copy when .shx is missing, so the person's folder is not changed
                raw = f.read()
            if not os.path.exists(path[:-4] + ".shx") and not os.path.exists(path[:-4] + ".SHX"):
                with tempfile.TemporaryDirectory() as d:
                    for e in (".prj", ".PRJ", ".dbf", ".DBF"):
                        if os.path.exists(path[:-4] + e):
                            with (
                                open(path[:-4] + e, "rb") as f,
                                open(os.path.join(d, "a" + e.lower()), "wb") as g,
                            ):
                                g.write(f.read())
                    with open(os.path.join(d, "a.shp"), "wb") as g:
                        g.write(raw)
                    return gpd.read_file(os.path.join(d, "a.shp"))
        parts = []  # KML, GPX, GPKG and GDB can hold several layers
        for name, kind in pyogrio.list_layers(path):
            if kind is None:
                continue
            g = gpd.read_file(path, layer=name)
            if len(g) and "geometry" in g and g.geometry.notna().any():
                parts.append(g[["geometry"]].set_crs(g.crs) if g.crs else g[["geometry"]])
        if not parts:
            raise ValueError("The file has no shapes.")
        first = next((p.crs for p in parts if p.crs), None)
        parts = [p.to_crs(first) if first and p.crs and p.crs != first else p for p in parts]
        return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=first)
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"I could not open {os.path.basename(path)}. {type(e).__name__}: {e}") from None


def _read_csv(path):
    import geopandas as gpd
    import pandas as pd

    t = pd.read_csv(path)
    col = {str(c).strip().lower(): c for c in t.columns}
    w = next((col[k] for k in ("wkt", "geometry", "geom", "the_geom") if k in col), None)
    if w is not None:
        return gpd.GeoDataFrame(geometry=gpd.GeoSeries.from_wkt(t[w].dropna()), crs=4326)
    x = next((col[k] for k in ("longitude", "lon", "lng", "long") if k in col), None)
    y = next((col[k] for k in ("latitude", "lat") if k in col), None)
    if x is None or y is None:
        raise ValueError("The CSV needs the columns latitude and longitude, or a WKT column.")
    t = t.dropna(subset=[x, y])
    return gpd.GeoDataFrame(geometry=gpd.points_from_xy(t[x], t[y]), crs=4326)


def _to_lonlat(g, crs, path):
    import numpy as np
    import shapely

    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    if g.empty:
        raise ValueError("The file has no shapes.")
    if g.crs is None:
        if crs is None:
            more = (
                " Please select the .prj file together with the .shp file."
                if path.lower().endswith(".shp")
                else ""
            )
            raise ValueError(f"{os.path.basename(path)} does not say its coordinate system.{more}")
        g = g.set_crs(crs)
    g = g[["geometry"]] if g.geometry.name == "geometry" else g[[g.geometry.name]].rename_geometry("geometry")
    g = g.to_crs(4326)
    g["geometry"] = shapely.force_2d(g.geometry.values)
    x0, y0, x1, y1 = g.total_bounds
    if not np.isfinite([x0, y0, x1, y1]).all() or x0 < -180.001 or x1 > 180.001 or y0 < -90.001 or y1 > 90.001:
        raise ValueError(
            "The coordinates are not real places on the Earth. Please check the coordinate system of the file."
        )
    return g.reset_index(drop=True)


def area_of(g):
    """All shapes -> (one GeoJSON area, "polygon" | "box" | "point"). Lines and points give the box around them."""
    import geopandas as gpd
    import shapely

    s = g.geometry.explode(index_parts=False)
    poly = s[s.geom_type.isin(["Polygon", "MultiPolygon"])]
    if len(poly):
        u = shapely.union_all(shapely.make_valid(poly.values))
        u = shapely.union_all([p for p in shapely.get_parts(u) if p.geom_type in ("Polygon", "MultiPolygon")])
        kind = "polygon"
    else:
        x0, y0, x1, y1 = s.total_bounds
        if max(x1 - x0, y1 - y0) < 0.0015:  # about 150 m: this is one place, not an area
            u, kind = shapely.Point((x0 + x1) / 2, (y0 + y1) / 2), "point"
        else:
            u, kind = shapely.box(x0, y0, x1, y1), "box"
    return json.loads(gpd.GeoSeries([u], crs=4326).to_json())["features"][0]["geometry"], kind


def for_map(g, most=4000):
    """The shapes for the map only. Very detailed shapes are made lighter, so the map stays fast."""
    import shapely

    n = int(shapely.get_num_coordinates(g.geometry.values).sum())
    if n > most:
        x0, y0, x1, y1 = g.total_bounds
        g = g.copy()
        g["geometry"] = g.geometry.simplify(max(x1 - x0, y1 - y0) / 1500)
        g = g[~g.geometry.is_empty]
    return json.loads(g[["geometry"]].to_json())

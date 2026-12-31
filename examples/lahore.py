"""Reproduce the single-scene reduced-resolution diagnostic in the README."""

import argparse
import json
import requests

from geoastra import reduced_resolution
from geoastra.model import REFINED_MODES, resolve
from geoastra.sources import OpenData

ITEM = "S2B_MSIL2A_20251102T053909_R005_T43RDQ_20251102T074606"
REGION = {
    "type": "Polygon",
    "coordinates": [
        [
            [74.282, 31.493],
            [74.308, 31.493],
            [74.308, 31.517],
            [74.282, 31.517],
            [74.282, 31.493],
        ]
    ],
}


def main() -> None:
    """Use the complete projected window so block boundaries are reproducible."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ai", action="store_true", help="Also run OpenSR with seed 42")
    args = parser.parse_args()
    source = OpenData()
    response = requests.get(f"{source.API}/stac/v1/collections/sentinel-2-l2a/items/{ITEM}", timeout=45)
    response.raise_for_status()
    source.items[ITEM] = response.json()
    x, crs, t = source.fetch(ITEM, REGION)
    if x.shape != (4, 269, 250) or crs.to_epsg() != 32643 or (t.c, t.f) != (431800, 3487130):
        raise ValueError("The source grid has changed. Inspect the new metadata before comparing scores.")
    results = {"scene": ITEM, "source": source.describe(ITEM), "crs": str(crs), "transform": list(t)[:6]}
    for method in ["cpu", "refined", "opensr", "opensr_balanced"] if args.ai else ["cpu", "refined"]:
        model, settings = resolve(method, seed=42)
        results[method] = {"settings": settings, "scores": reduced_resolution(x, model, seed=42, refine=method in REFINED_MODES)}
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

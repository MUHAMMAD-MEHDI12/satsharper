"""Refresh the offline Maxar footprints. Run from the repo root with an optional local GeoJSON path."""
import gzip
import json
from pathlib import Path
import sys

import requests

SOURCE = "https://raw.githubusercontent.com/opengeos/maxar-open-data/master/datasets/pakistan-flooding22.geojson"
TARGET = Path(__file__).resolve().parents[1] / "satsharper/data/pakistan-flooding22.json.gz"


def build(data):
    # Keep the original geometry and asset URL. No pixels or thumbnails are distributed.
    fields = ("catalog_id", "datetime", "gsd", "tile:clouds_percent", "tile:data_area", "utm_zone", "quadkey", "visual")
    rows = []
    for f in data["features"]:
        props = {name: f["properties"][name] for name in fields}
        if not props["visual"].startswith("https://maxar-opendata.s3.amazonaws.com/events/pakistan-flooding22/"):
            raise ValueError("Unexpected Maxar asset URL")
        rows.append({"geometry": f["geometry"], "properties": props})
    if not rows:
        raise ValueError("Empty event")
    payload = json.dumps({"source": SOURCE, "features": rows}, separators=(",", ":")).encode()
    TARGET.write_bytes(gzip.compress(payload, mtime=0))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        build(json.loads(Path(sys.argv[1]).read_bytes()))
    else:
        response = requests.get(SOURCE, timeout=60)
        response.raise_for_status()
        build(response.json())

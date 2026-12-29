"""Build compact, offline search indexes. Only public catalogue metadata, never image pixels.

Run from the repository root with a scratch cache directory as the first argument.
Use an empty directory to fetch the latest snapshot. The existing Pakistan index
is built separately by build_pakistan_index.py.
"""
import gzip
import json
from pathlib import Path
import sys
from urllib.parse import urljoin, urlsplit

import requests

DATA = Path(__file__).resolve().parents[1] / "geoastra/data"
MAXAR = "https://raw.githubusercontent.com/opengeos/maxar-open-data/master/datasets/{}.geojson"
VANTOR = "https://vantor-opendata.s3.amazonaws.com/events/catalog.json"


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def save(name, obj):
    (DATA / (name + ".json.gz")).write_bytes(gzip.compress(compact(obj).encode(), mtime=0))


def fetch(url, path):
    if path.exists():
        raw = path.read_bytes()
        return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)
    result = requests.get(url, timeout=60)
    result.raise_for_status()
    obj = result.json()
    if path.name.endswith(".collection.json"):
        obj = {"url": url, "collection": obj}
    raw = compact(obj).encode()
    path.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)
    return obj


def asset(url, provider):
    if not url.startswith(f"https://{provider}-opendata.s3.amazonaws.com/events/") or "?" in url:
        raise ValueError("Unexpected asset URL")
    return url


def build(cache):
    cache.mkdir(parents=True, exist_ok=True)
    summary = json.loads(gzip.decompress((DATA / "maxar_events.json.gz").read_bytes()))
    archive = {"maxar": {}, "vantor": [], "sources": [MAXAR, VANTOR]}
    pack = []
    number = 0
    for event in summary:
        name = event["id"]
        if name == "pakistan-flooding22":
            continue
        table = fetch(MAXAR.format(name), cache / (name + ".geojson.gz"))
        refs = archive["maxar"][name] = []
        for row in table["features"]:
            p = row["properties"]
            if not p.get("visual"):
                continue
            if not refs or refs[-1][0] != number:
                refs.append([number, len(pack), 0])
            refs[-1][2] += 1
            pack.append([p["catalog_id"], p["datetime"][:10], compact(row["geometry"]),
                         asset(p["visual"], "maxar"), p.get("gsd"), p.get("tile:clouds_percent"),
                         p.get("tile:data_area"), f"{p.get('utm_zone')}/{p.get('quadkey')}"])
            if len(pack) == 2000:
                save(f"footprints-{number:02}", pack)
                number += 1
                pack = []
        if sum(x[2] for x in refs) != event["images"]:
            raise ValueError(f"Coverage count changed for {name}")
    if pack:
        save(f"footprints-{number:02}", pack)
    root = fetch(VANTOR, cache / "root.json")
    for child in root["links"]:
        if child["rel"] != "child":
            continue
        url = asset(urljoin(VANTOR, child["href"]), "vantor")
        name = url.split("/")[-2]
        d = fetch(url, cache / (name + ".collection.json"))["collection"]
        rows = []
        for link in d["links"]:
            if link["rel"] != "item":
                continue
            ref = asset(urljoin(url, link["href"]), "vantor")
            path = cache / (name + "_" + urlsplit(ref).path.split("/")[-1] + ".stac")
            s = fetch(ref, path)
            props = s["properties"]
            keys = ("datetime", "phase", "eo:cloud_cover", "gsd", "pan_gsd")
            rows.append({"id": s["id"], "geometry": s["geometry"],
                         "properties": {k: props[k] for k in keys if k in props},
                         "assets": {"visual": {"href": asset(urljoin(ref, s["assets"]["visual"]["href"]), "vantor")}}})
        archive["vantor"].append([url, d, rows])
    save("archive", archive)


if __name__ == "__main__":
    build(Path(sys.argv[1]))

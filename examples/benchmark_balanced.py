"""Compare reconstruction settings on three fixed windows from the Knoxville example."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from geoastra.engine import block_mean, super_resolve
from geoastra.model import resolve


SHA256 = "e54357b5ccb673a542972bd470a522dd89f9227e5770127a639ff6cdda6a3050"
# (column, row), spatially disjoint from each other and the exploratory windows.
WINDOWS = ((640, 90), (1550, 0), (900, 1220))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="Original 2874 × 1623 GeoTIFF from Knoxville.ipynb")
    parser.add_argument("--ai", action="store_true", help="Include Fast and Balanced with the same checkpoint")
    args = parser.parse_args()
    if hashlib.sha256(args.file.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Use the original Knoxville scene from examples/Knoxville.ipynb.")
    model = resolve("opensr")[0] if args.ai else None
    methods = [("Bicubic", None, False), ("Refined", None, True)]
    if args.ai:
        methods.extend([("Fast", model, False), ("Balanced", model, True)])
    errors = {name: [] for name, _, _ in methods}
    with rasterio.open(args.file) as src:
        for col, row in WINDOWS:
            target = src.read(window=Window(col, row, 384, 384)).astype("float32") / 10000
            if target.shape != (4, 384, 384) or target.min() <= 0:
                raise ValueError("Expected a complete four-band evaluation window.")
            coarse = block_mean(target)
            for name, predictor, refine in methods:
                pred = super_resolve(coarse, predictor, seed=42, refine=refine)
                mse = float(np.square(pred.astype("float64") - target).mean())
                errors[name].append(mse)
                print(f"{col:4d} {row:4d}   {name:10s}   RMSE {np.sqrt(mse):.7f}", flush=True)
    print("Pooled reflectance RMSE for the reduced-scale test")
    for name, values in errors.items():
        print(f"{name:10s}   {np.sqrt(np.mean(values)):.7f}")


if __name__ == "__main__":
    main()

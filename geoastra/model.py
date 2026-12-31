"""Optional OpenSR backend. CPU interpolation never imports Torch."""

from functools import lru_cache
import hashlib
from pathlib import Path
import sys
from threading import RLock

from .engine import AI_SHARE, CONTRAST_LIMIT
from .jobs import checkpoint

_INFERENCE_LOCK = RLock()
CPU_QUERY_CHUNK = 512
REFINED_MODES = ("refined", "opensr_balanced")
AI_MODES = {
    "opensr_balanced": ("dpm_solver++", 3, "Balanced · DPM-Solver++"),
    "opensr": ("dpm_solver++", 3, "DPM-Solver++"),
    "opensr_detail": ("ddim", 100, "DDIM"),
}

CHECKPOINT = "opensr-ldsrs2_v1_0_0.ckpt"
DIGEST = "e2621e3912eb7c14867c3d20c9029607ba941be8e166dc09621860fcac27dc3a"


def _weights() -> Path:
    """Verify the published checkpoint before deserialization. Reuse old downloads."""
    import requests
    from tempfile import NamedTemporaryFile

    folder = Path.home() / ".cache" / "geoastra"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / CHECKPOINT
    legacy = folder.parent / "satsharper" / CHECKPOINT
    if not target.exists() and legacy.is_file():
        target = legacy
    if not target.exists() and Path(CHECKPOINT).is_file():
        target = Path(CHECKPOINT).resolve()
    tmp = None
    try:
        if not target.exists():
            url = f"https://huggingface.co/simon-donike/RS-SR-LTDF/resolve/main/{CHECKPOINT}"
            with requests.get(url, stream=True, timeout=(10, 90)) as response:
                response.raise_for_status()
                with NamedTemporaryFile(dir=folder, delete=False) as f:
                    tmp = Path(f.name)
                    for chunk in response.iter_content(1024 * 1024):
                        checkpoint()
                        f.write(chunk)
        digest = hashlib.sha256()
        with (tmp or target).open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                checkpoint()
                digest.update(block)
        if digest.hexdigest() != DIGEST:
            raise ValueError(f"OpenSR weights failed verification. Check {target} or choose CPU interpolation.")
        if tmp:
            tmp.replace(target)
        return target
    except (requests.RequestException, OSError):
        raise ValueError(
            "Cannot cache OpenSR weights. Check the connection and free space, or use CPU interpolation."
        ) from None
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


def _chunk_cpu_attention(net):
    """Limit temporary scores while each query still attends to the entire tile."""
    from opensr_model.autoencoder.utils import AttnBlock

    for layer in net.modules():
        if isinstance(layer, AttnBlock):
            layer.query_chunk_size = CPU_QUERY_CHUNK


@lru_cache(maxsize=1)
def _network():
    """Load verified OpenSR weights once on CUDA when available, otherwise CPU."""
    if sys.version_info < (3, 12):
        raise ValueError("OpenSR 1.2.3 requires Python 3.12 or newer. CPU interpolation works here.")
    try:
        import torch
        import opensr_model
        from importlib.resources import files
        from omegaconf import OmegaConf
    except ImportError as e:
        raise ValueError(
            f"Missing {e.name}. Run the GeoAstra notebook setup with USE_AI = True in this kernel, then restart."
        ) from None
    weights = _weights()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = OmegaConf.load(str(files("opensr_model").joinpath("configs/config_10m.yaml")))
    net = opensr_model.SRLatentDiffusion(cfg, device=device)
    net.load_pretrained(str(weights))
    if device == "cpu":
        _chunk_cpu_attention(net)
    net.eval()

    return net, device


def load_model(steps: int = 3, *, sampler: str = "dpm_solver++", denoising=None):
    """Share weights between presets. Select the sampler after loading the checkpoint."""
    with _INFERENCE_LOCK:
        checkpoint()
        net, device = _network()

    def predict(x):
        checkpoint()
        # OpenSR 1.2.3 calls the diffusion wrapper once per denoising step.
        # Stop cancelled jobs during a long DDIM tile, including the spread runs.
        count = 0

        def after_step(_module, _inputs, _output):
            nonlocal count
            checkpoint()
            count += 1
            if denoising:
                denoising(count, steps)

        hook = net.model.model.register_forward_hook(after_step)
        try:
            return net(x, sampler=sampler, sampling_steps=steps, spectral_correction="back_projection")
        finally:
            hook.remove()

    predict.device_name = device
    return predict


def resolve(method: str, model=None, seed: int = 42, *, denoising=None):
    """Resolve the selected method and the exact metadata to save."""
    from ._version import __version__
    import numpy as np
    import rasterio
    import PIL

    meta = {
        "GeoAstra": __version__,
        "Python": sys.version.split()[0],
        "NumPy": np.__version__,
        "Rasterio": rasterio.__version__,
        "Pillow": PIL.__version__,
        "Grid": "2.5 m estimate from 10 m",
        "Bands": "B04 B03 B02 B08",
        "Output scale": 0.0001,
        "NoData": 0,
        "Mask": "Exclude missing or nonpositive values in any input band",
    }
    if model is not None:
        meta.update(
            Method="Custom model", Callable=getattr(model, "__qualname__", type(model).__name__), Seed=seed
        )
    elif method == "refined":
        meta.update(Method="Bicubic with residual back-projection", Device="CPU",
                    Correction="One signed residual pass and source block means")
    elif method == "cpu":
        meta.update(Method="Bicubic interpolation with constrained block means", Device="CPU")
    elif method in AI_MODES:
        import importlib.metadata

        sampler, steps, name = AI_MODES[method]
        model = load_model(steps, sampler=sampler, denoising=denoising)
        meta.update(
            Method="LDSR-S2",
            Checkpoint=CHECKPOINT,
            SHA256=DIGEST,
            Device=model.device_name,
            Sampler=f"{name} / {steps} steps",
            Correction="Back-projection and source block means",
            Seed=seed,
            OpenSR=importlib.metadata.version("opensr-model"),
            Torch=importlib.metadata.version("torch"),
        )
        if method == "opensr_balanced":
            meta.update(Correction="Refined baseline + contrast-limited OpenSR residual",
                        AI_residual_cap=AI_SHARE, local_contrast_cap=CONTRAST_LIMIT)
        if model.device_name == "cpu":
            meta["Autoencoder query chunk"] = CPU_QUERY_CHUNK
    else:
        raise ValueError("Choose refined, cpu, opensr_balanced, opensr or opensr_detail.")
    return model, meta

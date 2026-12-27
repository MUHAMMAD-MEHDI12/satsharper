"""The AI model: LDSR-S2 by ESA OpenSR (Donike et al. 2025, doi:10.1109/JSTARS.2025.3542220)."""
_READY = {}


def load_model(steps=3):
    """Loads the trained model once. The first time, it downloads the weights from the OpenSR team."""
    if "net" not in _READY:
        try:
            import torch, opensr_model
            from importlib.resources import files
            from omegaconf import OmegaConf
        except ImportError as e:
            raise ValueError(f"A part of the AI model is missing ({e.name}). Please run: pip install opensr-model") from None
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cfg = OmegaConf.load(str(files("opensr_model").joinpath("configs/config_10m.yaml")))
        net = opensr_model.SRLatentDiffusion(cfg, device=device)
        try:
            net.load_pretrained(cfg.ckpt_version)
        except Exception as e:
            raise ValueError(f"The AI model could not be downloaded. Please check the internet and try again. ({type(e).__name__}: {e})") from None
        net.eval()
        _READY.update(net=net, device=device)
    net = _READY["net"]
    return lambda x: net(x, sampler="dpm_solver++", sampling_steps=steps, spectral_correction="back_projection")


def has_gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False

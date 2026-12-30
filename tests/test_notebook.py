"""VS Code setup and interrupting first-run model preparation."""

import asyncio
import json
from pathlib import Path

import pytest
import requests

from geoastra import model


def test_notebooks_install_main_and_offer_ai():
    repo = Path(__file__).resolve().parents[1]
    for name in ("GeoAstra.ipynb", "examples/Knoxville.ipynb"):
        notebook = json.loads((repo / name).read_text(encoding="utf-8"))
        cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
        assert "GeoAstra[ai] @ https://api.github.com/repositories/1514165302/zipball/main" in cells[0]
        assert "opensr_detail" in "\n".join(cells[1:])


@pytest.mark.parametrize("cached", [False, True])
def test_cancel_model_preparation(tmp_path, monkeypatch, cached):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / ".cache" / "geoastra"
    target = folder / model.CHECKPOINT
    if cached:
        folder.mkdir(parents=True)
        target.write_bytes(b"existing model")

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def raise_for_status(self):
            pass

        def iter_content(self, size):
            yield b"download"
            pytest.fail("continued after cancellation")

    def download(*args, **kwargs):
        assert not cached
        return Response()

    def stop():
        raise asyncio.CancelledError

    monkeypatch.setattr(requests, "get", download)
    monkeypatch.setattr(model, "checkpoint", stop)
    with pytest.raises(asyncio.CancelledError):
        model._weights()
    assert list(folder.iterdir()) == ([target] if cached else [])
    if cached:
        assert target.read_bytes() == b"existing model"


def test_cpu_attention_uses_full_context():
    torch = pytest.importorskip("torch")
    block_type = pytest.importorskip("opensr_model.autoencoder.utils").AttnBlock
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(42)
        layer = block_type(32).eval()
        net = torch.nn.Sequential(layer)
        x = torch.randn(1, 32, 23, 25)  # 575 queries, including a partial final chunk
        reference = net(x)
        model._chunk_cpu_attention(net)
        assert layer.query_chunk_size == 512
        torch.testing.assert_close(net(x), reference, rtol=1e-5, atol=1e-6)

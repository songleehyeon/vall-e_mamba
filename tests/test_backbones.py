"""Smoke tests: both backbones build, train one step and generate.

    pytest tests/            # needs a CUDA GPU (mamba-ssm has no CPU kernel)
"""

import sys

import pytest
import torch

_argv, sys.argv = sys.argv, sys.argv[:1]  # vall_e.config parses sys.argv on import
from vall_e.vall_e.ar import AR  # noqa: E402
from vall_e.vall_e.nar import NAR  # noqa: E402

sys.argv = _argv

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

N_TOKENS = 1024
KW = dict(d_model=64, n_heads=4, n_layers=2)


def _inputs(device="cuda"):
    lens = [(7, 30, 40), (5, 25, 33)]  # different lengths -> exercises padding
    text = [torch.randint(0, 50, (t,), device=device) for t, _, _ in lens]
    proms = [torch.randint(0, N_TOKENS, (p, 8), device=device) for _, p, _ in lens]
    resps = [torch.randint(0, N_TOKENS, (r, 8), device=device) for _, _, r in lens]
    return text, proms, resps


@pytest.mark.parametrize("backbone", ["transformer", "mamba"])
def test_ar_train_and_generate(backbone):
    torch.manual_seed(0)
    model = AR(N_TOKENS, backbone=backbone, **KW).cuda()
    text, proms, resps = _inputs()
    model(text, proms, resp_list=[r[:, 0] for r in resps])
    loss = sum(model.loss.values())
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in model.blocks.parameters())

    model.eval()
    with torch.inference_mode():
        out = model(text, proms, max_steps=5)
    assert len(out) == 2 and all(o.ndim == 1 and len(o) <= 5 for o in out)


@pytest.mark.parametrize("backbone", ["transformer", "mamba"])
def test_nar_train_and_generate(backbone):
    torch.manual_seed(0)
    model = NAR(N_TOKENS, backbone=backbone, **KW).cuda()
    text, proms, resps = _inputs()
    model(text, proms, resps_list=resps)
    loss = sum(model.loss.values())
    assert torch.isfinite(loss)
    loss.backward()

    model.eval()
    with torch.inference_mode():
        out = model(text, proms, resps_list=[r[:, :1] for r in resps])
    assert [tuple(o.shape) for o in out] == [tuple(r.shape) for r in resps]


@pytest.mark.parametrize("backbone", ["transformer", "mamba"])
def test_ar_is_causal(backbone):
    """Changing a future response token must not change earlier logits."""
    torch.manual_seed(0)
    model = AR(N_TOKENS, backbone=backbone, **KW).cuda().eval()
    text, proms, resps = _inputs()
    text, proms, resp = text[:1], proms[:1], resps[0][:, 0]

    def hidden(resp):
        x_list = model._samplewise_merge_tensors(
            model.text_emb(text), model.proms_emb(proms), model.resps_emb([resp[:, None]]),
            sep=model.sep,
        )
        x = torch.stack(x_list)
        m = torch.ones_like(x[..., :1])
        x = model.sin_emb.add_pe(x)
        for block in model.blocks:
            x = block(x, m, None)
        return x[0]

    with torch.inference_mode():
        a = hidden(resp)
        resp2 = resp.clone()
        resp2[-1] = (resp2[-1] + 1) % N_TOKENS
        b = hidden(resp2)
    assert torch.allclose(a[:-1], b[:-1], atol=1e-5)
    assert not torch.allclose(a[-1], b[-1], atol=1e-5)

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.widen import widen  # noqa: E402
from rl.core import NA, NF  # noqa: E402
from rl.net import Net, from_flat  # noqa: E402


def _random_net(nh: int = 16, nf: int = NF, seed: int = 0) -> Net:
    torch.manual_seed(seed)
    net = Net(nh, nf)
    for p in net.parameters():
        torch.nn.init.normal_(p, 0, 0.3)
    return net


def test_widen_preserves_function_and_shapes():
    net = _random_net(nh=16, nf=NF, seed=0)
    widened = widen(net, 24, seed=0)

    assert widened.nh == 24
    assert widened.nf == NF
    assert widened.l1.weight.shape == (24, NF)
    assert widened.l1.bias.shape == (24,)
    assert widened.l2.weight.shape == (24, 24)
    assert widened.l2.bias.shape == (24,)
    assert widened.pi.weight.shape == (NA, 24)
    assert widened.pi.bias.shape == (NA,)
    assert widened.v.weight.shape == (1, 24)
    assert widened.v.bias.shape == (1,)

    torch.manual_seed(1)
    x = torch.randn(256, NF)
    legal = torch.ones(256, NA)
    with torch.no_grad():
        l0, v0 = net(x, legal)
        l1, v1 = widened(x, legal)
    assert float((l0 - l1).abs().max()) < 1e-5
    assert float((v0 - v1).abs().max()) < 1e-5


def test_widen_breaks_symmetry():
    net = _random_net(nh=16, nf=NF, seed=1)
    widened = widen(net, 24, seed=2)

    found_l1_split = False
    for j in range(16, 24):
        for s in range(16):
            if torch.equal(widened.l1.weight[s], widened.l1.weight[j]):
                assert not torch.allclose(widened.l2.weight[:, s], widened.l2.weight[:, j])
                found_l1_split = True
                break
    assert found_l1_split

    found_l2_split = False
    for j in range(16, 24):
        for s in range(16):
            if torch.equal(widened.l2.bias[s], widened.l2.bias[j]):
                assert not torch.allclose(widened.pi.weight[:, s], widened.pi.weight[:, j])
                found_l2_split = True
                break
    assert found_l2_split


def test_widen_flat_roundtrip_and_large_expansion():
    net = _random_net(nh=16, nf=NF, seed=3)
    widened = widen(net, 40, seed=4)
    rt = from_flat(widened.flat())

    assert rt.nh == 40
    assert rt.nf == NF
    for p0, p1 in zip(widened.parameters(), rt.parameters()):
        assert torch.equal(p0, p1)

    x = torch.randn(64, NF)
    with torch.no_grad():
        l0, v0 = net(x)
        l1, v1 = rt(x)
    assert float((l0 - l1).abs().max()) < 1e-5
    assert float((v0 - v1).abs().max()) < 1e-5


def test_widen_cli(tmp_path, monkeypatch):
    from experiments import widen as widen_mod

    src_path = tmp_path / "src.npy"
    out_path = tmp_path / "out.npy"
    net = _random_net(nh=16, nf=NF, seed=5)
    np.save(src_path, net.flat())

    monkeypatch.setattr(sys, "argv", ["widen.py", str(src_path), str(out_path), "--nh", "24", "--seed", "0"])
    widen_mod.main()

    loaded = from_flat(np.load(out_path))
    assert loaded.nh == 24
    assert loaded.nf == NF

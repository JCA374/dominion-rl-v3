"""Function-preserving Net2Net widening of a saved policy/value network.

    python experiments/widen.py SRC.npy OUT.npy --nh 384 --seed 0
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl.core import NA  # noqa: E402
from rl.net import Net, load  # noqa: E402


def _mapping_and_splits(nh: int, new_nh: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sample source mapping g[0..new_nh-1] -> 0..nh-1 and positive per-copy fractions summing to 1."""
    extra = new_nh - nh
    src = rng.choice(nh, size=extra, replace=(extra > nh))
    g = np.concatenate([np.arange(nh, dtype=np.int64), src])
    f = np.ones(new_nh, dtype=np.float64)
    for s in range(nh):
        idx = np.where(g == s)[0]
        if idx.size > 1:
            u = 0.25 + 0.5 * rng.random(idx.size)
            f[idx] = u / u.sum()
    return g, f


def widen(net: Net, new_nh: int, seed: int = 0) -> Net:
    """Return a wider Net(new_nh, net.nf) computing the same function as net."""
    nh = net.nh
    if new_nh < nh:
        raise ValueError(f"new_nh ({new_nh}) must be >= net.nh ({nh})")
    rng = np.random.default_rng(seed)
    g1, f1 = _mapping_and_splits(nh, new_nh, rng)
    g2, f2 = _mapping_and_splits(nh, new_nh, rng)

    out = Net(new_nh, net.nf)
    f1_t = torch.from_numpy(f1).to(dtype=net.l2.weight.dtype)
    f2_t = torch.from_numpy(f2).to(dtype=net.pi.weight.dtype)

    with torch.no_grad():
        out.l1.weight.copy_(net.l1.weight[g1])
        out.l1.bias.copy_(net.l1.bias[g1])
        out.l2.weight.copy_(net.l2.weight[g2][:, g1] * f1_t[None, :])
        out.l2.bias.copy_(net.l2.bias[g2])
        out.pi.weight.copy_(net.pi.weight[:, g2] * f2_t[None, :])
        out.pi.bias.copy_(net.pi.bias)
        out.v.weight.copy_(net.v.weight[:, g2] * f2_t[None, :])
        out.v.bias.copy_(net.v.bias)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Function-preserving Net2Net widening of a saved .npy net.")
    ap.add_argument("src", help="source .npy (or .pt) model path")
    ap.add_argument("out", help="destination .npy model path")
    ap.add_argument("--nh", type=int, default=384, help="target hidden width (default: 384)")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed (default: 0)")
    args = ap.parse_args()

    src = load(args.src)
    widened = widen(src, args.nh, seed=args.seed)
    np.save(args.out, widened.flat())

    with torch.no_grad():
        x = torch.randn(4096, src.nf)
        legal = torch.ones(4096, NA)
        l0, v0 = src(x, legal)
        l1, v1 = widened(x, legal)
        max_dl = float((l0 - l1).abs().max())
        max_dv = float((v0 - v1).abs().max())

    print(f"max |logits diff| = {max_dl:.3e}, max |value diff| = {max_dv:.3e}")
    if not (max_dl < 1e-4 and max_dv < 1e-4):
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Falsification test: fine-tune c2 on bv-v1's search-teacher labels with a linear teacher-advantage policy
gradient plus a KL anchor to c2, and check whether it beats c2.

Data: bv-v1/data/p1/shard_*.npz (buy-decision states). Q[s,:] is the teacher's win-probability estimate for the
candidate actions (CAND = finite slots, ~7/34); POL is c2's own softmax over CAND, fixed throughout. Both POL and
the advantage A(s,a) = Q(s,a) - sum_b POL(s,b) Q(s,b) depend only on the frozen c2 net and the static labels, so
they are precomputed once, not inside the training loop. Loss per state:

    -sum_{a in CAND} POL(a) * A_scaled(a) * log pi(a|s)        (linear policy gradient, A_scaled = A / std(A))
    + lam_kl * KL(POL || pi)                                    (anchor to c2, over CAND)
    + 0.5 * vcoef * (v(s) - (2*Q[s,INC]-1))^2                   (value head regresses the incumbent's graded win prob)

States whose kingdom hash (bv-v1's collect.split_of) matches results/holdout.json's reserved kingdoms are dropped.
Only SPLIT 1 (dev, reported on) and SPLIT 2 (train) rows are loaded; SPLIT 0 is unused and skipped to save memory.

    nice -n 10 .venv/bin/python -u experiments/teacher_pg.py --lam_kl 1 3 10 --epochs 6 --out runs/tpg
Out: runs/tpg/tpg_kl{lam}.npy (net.flat()), results/teacher_pg.json (per-config epoch metrics, dev regret, h2h).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from rl.net import load  # noqa: E402

BV_DATA = os.path.join(ROOT, "..", "bv-v1", "data", "p1")
C2_PATH = "opponents/rl3_c2_2654.npy"
VCOEF = 0.5
LR = 1e-4
BATCH = 4096


def kh_of(kingdom_key: str) -> int:
    """bv-v1 collect.py's split_of: sha1 of the comma-joined sorted card names, first 8 hex digits as an int."""
    return int(hashlib.sha1(kingdom_key.encode()).hexdigest()[:8], 16)


def load_dataset(holdout_path):
    """X, Q, INC, SPLIT for every SPLIT in (1, 2) row across bv-v1/data/p1's shards, minus holdout kingdoms.
    Returns the arrays plus (total_raw, n_split0, n_holdout_dropped): total_raw rows seen; n_split0 of them are
    SPLIT==0 (unused, not loaded); n_holdout_dropped are SPLIT in (1,2) but on a reserved holdout kingdom."""
    holdout = np.array(sorted({kh_of(k) for k in json.load(open(holdout_path))["kingdoms"]}), np.int64)
    files = sorted(glob.glob(os.path.join(BV_DATA, "shard_*.npz")))
    assert files, f"no shards found under {BV_DATA}"

    # pass 1: cheap arrays only (npz lazily decompresses per-array), to size the final buffers once.
    keep_masks, counts, total_raw, n_split0, n_holdout_dropped = [], [], 0, 0, 0
    for f in files:
        d = np.load(f)
        sp, kh = d["SPLIT"], d["KH"]
        total_raw += len(sp)
        n_split0 += int((sp == 0).sum())
        relevant = sp != 0
        on_holdout = np.isin(kh, holdout)
        n_holdout_dropped += int((relevant & on_holdout).sum())
        keep = relevant & ~on_holdout
        keep_masks.append(keep)
        counts.append(int(keep.sum()))
    n = sum(counts)
    X = np.empty((n, 413), np.float32)
    Q = np.empty((n, 34), np.float32)
    INC = np.empty(n, np.int64)
    SPLIT = np.empty(n, np.int8)

    # pass 2: fill the preallocated arrays shard by shard (no full-dataset list + concatenate).
    o = 0
    for f, keep, c in zip(files, keep_masks, counts):
        if c == 0:
            continue
        d = np.load(f)
        X[o:o + c] = d["X"][keep]
        Q[o:o + c] = d["Q"][keep]
        INC[o:o + c] = d["INC"][keep]
        SPLIT[o:o + c] = d["SPLIT"][keep]
        o += c
    assert o == n
    return X, Q, INC, SPLIT, total_raw, n_split0, n_holdout_dropped


def precompute(X, Q, INC, split, c2):
    """Everything that only depends on the frozen c2 net and the static labels: POL, logp_c2, A_scaled, target_v,
    cand mask, and the two regret baselines (net-free, since both read off the fixed Q)."""
    n = X.shape[0]
    cand = np.isfinite(Q)
    Q_safe = np.nan_to_num(Q, nan=0.0).astype(np.float32)
    cand_t = torch.from_numpy(cand.astype(np.uint8))
    Xt = torch.from_numpy(X)
    c2.eval()
    POL = np.empty((n, 34), np.float32)
    logp_c2 = np.empty((n, 34), np.float32)
    with torch.no_grad():
        for i in range(0, n, 50000):
            sl = slice(i, min(i + 50000, n))
            logits, _ = c2(Xt[sl], cand_t[sl])
            lp = F.log_softmax(logits, dim=-1)
            logp_c2[sl] = lp.numpy()
            POL[sl] = lp.exp().numpy()
    baseline = (POL * Q_safe).sum(1)
    A = (Q_safe - baseline[:, None]) * cand
    train_mask = split == 2
    std_a = A[cand & train_mask[:, None]].std()
    A_scaled = (A / std_a).astype(np.float32)
    target_v = (2.0 * Q[np.arange(n), INC] - 1.0).astype(np.float32)
    qmax = np.where(cand, Q_safe, -np.inf).max(1)
    c2_argmax = np.where(cand, logp_c2, -1e30).argmax(1)
    c2_regret = qmax - Q_safe[np.arange(n), c2_argmax]
    return dict(cand=cand, POL=POL, logp_c2=logp_c2, A_scaled=A_scaled, target_v=target_v,
                qmax=qmax, c2_regret=c2_regret, std_a=float(std_a))


def loss_parts(net, X, cand_t, POL_t, logp_c2_t, A_t, target_v_t, lam_kl):
    logits, v = net(X, cand_t)
    logp = F.log_softmax(logits, dim=-1)
    pol_loss = -(POL_t * A_t * logp).sum(-1).mean()
    kl = (POL_t * (logp_c2_t - logp)).sum(-1).mean()
    v_loss = 0.5 * VCOEF * ((v - target_v_t) ** 2).mean()
    return pol_loss, kl, v_loss, logp


def dev_metrics(net, Xd, pre, idx_dev, lam_kl):
    """Dev-set loss parts under this config's lam_kl, plus the teacher-regret of the net's own greedy action vs
    c2's (both measured against the same fixed max_a Q), and the mean KL(c2 || net) (same number as kl above)."""
    cand_t = torch.from_numpy(pre["cand"][idx_dev].astype(np.uint8))
    POL_t = torch.from_numpy(pre["POL"][idx_dev])
    logp_c2_t = torch.from_numpy(pre["logp_c2"][idx_dev])
    A_t = torch.from_numpy(pre["A_scaled"][idx_dev])
    target_v_t = torch.from_numpy(pre["target_v"][idx_dev])
    with torch.no_grad():
        pol_loss, kl, v_loss, logp = loss_parts(net, Xd, cand_t, POL_t, logp_c2_t, A_t, target_v_t, lam_kl)
        net_argmax = np.where(pre["cand"][idx_dev], logp.numpy(), -1e30).argmax(1)
    qmax = pre["qmax"][idx_dev]
    q_at_net_argmax = np.take_along_axis(pre["_Qsafe"][idx_dev], net_argmax[:, None], axis=1).squeeze(1)
    return {
        "pol_loss": float(pol_loss), "kl": float(kl), "v_loss": float(v_loss),
        "total_loss": float(pol_loss + lam_kl * kl + v_loss),
        "net_regret": float(np.mean(qmax - q_at_net_argmax)),
        "c2_regret": float(pre["c2_regret"][idx_dev].mean()),
        "mean_kl_to_c2": float(kl),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam_kl", type=float, nargs="+", default=[1, 3, 10])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--out", default="runs/tpg")
    ap.add_argument("--holdout", default="results/holdout.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--skip_h2h", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(2)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs("results", exist_ok=True)

    t0 = time.time()
    X, Q, INC, SPLIT, total_raw, n_split0, n_holdout_dropped = load_dataset(args.holdout)
    n = X.shape[0]
    n_train = int((SPLIT == 2).sum())
    n_dev = int((SPLIT == 1).sum())
    print(f"loaded {n} states (train {n_train}, dev {n_dev}) from {total_raw} raw rows "
          f"({n_split0} SPLIT==0 unused, {n_holdout_dropped} dropped for a holdout kingdom); {time.time()-t0:.1f}s")

    c2 = load(C2_PATH)
    pre = precompute(X, Q, INC, SPLIT, c2)
    pre["_Qsafe"] = np.nan_to_num(Q, nan=0.0).astype(np.float32)
    print(f"precompute done ({time.time()-t0:.1f}s total); std(A)={pre['std_a']:.4f}")

    Xt_full = torch.from_numpy(X)
    idx_train = np.where(SPLIT == 2)[0]
    idx_dev = np.where(SPLIT == 1)[0]
    Xdev = Xt_full[idx_dev]

    results = {"meta": {"n_total": n, "n_train": n_train, "n_dev": n_dev, "total_raw": total_raw,
                         "n_split0_unused": n_split0, "n_holdout_dropped": n_holdout_dropped,
                         "std_a": pre["std_a"], "c2_regret_dev": float(pre["c2_regret"][idx_dev].mean())},
               "configs": {}}

    cand_train_all = pre["cand"][idx_train]
    POL_train_all = pre["POL"][idx_train]
    logp_c2_train_all = pre["logp_c2"][idx_train]
    A_train_all = pre["A_scaled"][idx_train]
    target_v_train_all = pre["target_v"][idx_train]

    for lam_kl in args.lam_kl:
        tag = f"tpg_kl{lam_kl:g}"
        print(f"=== {tag} ===")
        net = load(C2_PATH)
        opt = torch.optim.Adam(net.parameters(), lr=args.lr)
        rng = np.random.default_rng(args.seed)
        epoch_log = []
        for epoch in range(1, args.epochs + 1):
            te0 = time.time()
            perm = rng.permutation(n_train)
            net.train()
            for i in range(0, n_train, BATCH):
                bi = perm[i:i + BATCH]
                xb = Xt_full[idx_train[bi]]
                cand_b = torch.from_numpy(cand_train_all[bi].astype(np.uint8))
                POL_b = torch.from_numpy(POL_train_all[bi])
                logp_c2_b = torch.from_numpy(logp_c2_train_all[bi])
                A_b = torch.from_numpy(A_train_all[bi])
                tv_b = torch.from_numpy(target_v_train_all[bi])
                pol_loss, kl, v_loss, _ = loss_parts(net, xb, cand_b, POL_b, logp_c2_b, A_b, tv_b, lam_kl)
                loss = pol_loss + lam_kl * kl + v_loss
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            m = dev_metrics(net, Xdev, pre, idx_dev, lam_kl)
            m["epoch"] = epoch
            m["secs"] = round(time.time() - te0, 1)
            epoch_log.append(m)
            print(f"  epoch {epoch}: pol={m['pol_loss']:.4f} kl={m['kl']:.4f} v={m['v_loss']:.4f} "
                  f"net_regret={m['net_regret']:.4f} c2_regret={m['c2_regret']:.4f} ({m['secs']}s)")

        out_path = os.path.join(args.out, f"tpg_kl{lam_kl:g}.npy")
        np.save(out_path, net.flat())
        print(f"saved {out_path}")

        cfg_result = {"lam_kl": lam_kl, "epochs": epoch_log, "net_path": out_path}

        if not args.skip_h2h:
            name = f"tpg_kl{lam_kl:g}_peek"
            cmd = ["nice", ".venv/bin/python", "experiments/h2h.py", out_path, "c2",
                   "--name", name, "--stream", "peek", "--kingdoms", "500", "--workers", "2"]
            print("running:", " ".join(cmd))
            th0 = time.time()
            subprocess.run(cmd, cwd=ROOT, check=True)
            h2h_out = json.load(open(os.path.join(ROOT, "results", f"h2h_{name}.json")))
            cfg_result["h2h"] = {"score": h2h_out["score"], "ci95": h2h_out["ci95"], "secs": h2h_out["secs"]}
            print(f"  h2h: score={h2h_out['score']} ci95={h2h_out['ci95']} ({time.time()-th0:.0f}s)")

        results["configs"][tag] = cfg_result
        json.dump(results, open("results/teacher_pg.json", "w"), indent=1)

    results["meta"]["wall_secs"] = round(time.time() - t0)
    json.dump(results, open("results/teacher_pg.json", "w"), indent=1)
    print(f"done, total wall time {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

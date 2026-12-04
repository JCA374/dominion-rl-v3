"""End of the c3 push: pick c3c's best checkpoint on the reserved late stream, then the one promotion test on the
sealed promo stream (2,000 kingdoms x 2 seats vs c2), plus regression checks against older opponents on the same
fresh kingdoms for the candidate and for c2 (so the two compare on identical games).

    python experiments/final_pick.py [--run c3c] [--every 100] [--last 3] [--top 5]
Out: results/final_pick.json. Promotion bar: score >= 53% vs c2 with the 95% interval above 50%, and no older-opponent
score more than 2 points below c2's on the same games.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
C2 = "opponents/rl3_c2_2654.npy"


def h2h(a, b, name, stream, kingdoms, manifest=True):
    cmd = [sys.executable, "experiments/h2h.py", a, b, "--name", name, "--stream", stream, "--kingdoms", str(kingdoms),
           "--workers", "5"] + (["--manifest", "results/holdout.json"] if manifest else [])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    r = json.load(open(f"results/h2h_{name}.json"))
    return {"score": r["score"], "ci95": r["ci95"], "games": r["games"], "errors": r["errors"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="c3c")
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--last", type=int, default=3, help="the newest checkpoints (multiples of --every)")
    ap.add_argument("--top", type=int, default=5, help="plus the best checkpoints by their peek checks")
    a = ap.parse_args()
    its = sorted(int(re.search(r"net_(\d+)\.npy$", p).group(1)) for p in glob.glob(f"runs/{a.run}/net_*.npy"))
    peeks = {}                                                   # earlier checks (peek stream, not reserved)
    for f in glob.glob(f"results/h2h_peek_{a.run}_*.json"):
        peeks[int(re.search(r"_(\d+)\.json$", f).group(1))] = json.load(open(f))["score"]
    top = sorted(peeks, key=peeks.get, reverse=True)[:a.top]
    last = [i for i in its if i % a.every == 0][-a.last:]
    cands = sorted({i for i in top + last if os.path.exists(f"runs/{a.run}/net_{i}.npy")})
    out = {"run": a.run, "candidates": cands, "late": {}}
    for i in cands:                                              # checkpoint choice: reserved late stream
        out["late"][i] = h2h(f"runs/{a.run}/net_{i}.npy", "c2", f"late_{a.run}_{i}", "late", 1000)
    best = max(cands, key=lambda i: out["late"][i]["score"])
    net = f"runs/{a.run}/net_{best}.npy"
    out["pick"] = {"iter": best, "net": net}
    out["promo"] = h2h(net, "c2", f"promo_{a.run}_{best}", "promo", 2000)    # sealed: the one promotion test
    out["regression"] = {}
    for opp in ["champion", "ga", "c1", "rlv2"]:                # same fresh kingdoms for the candidate and for c2
        out["regression"][opp] = {"candidate": h2h(net, opp, f"reg_{a.run}_{best}_{opp}", "regress", 500, False),
                                  "c2": h2h(C2, opp, f"reg_c2_{opp}", "regress", 500, False)}
    p = out["promo"]
    worst = min(v["candidate"]["score"] - v["c2"]["score"] for v in out["regression"].values())
    out["worst_regression_pts"] = round(100 * worst, 2)
    out["promoted"] = bool(p["score"] >= 0.53 and p["ci95"][0] > 0.5 and worst >= -0.02 and p["errors"] == 0)
    json.dump(out, open("results/final_pick.json", "w"), indent=1)
    print(json.dumps({"pick": out["pick"], "promo": p, "worst_regression_pts": out["worst_regression_pts"],
                      "promoted": out["promoted"]}))


if __name__ == "__main__":
    main()

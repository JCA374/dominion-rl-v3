"""The hour-12 A/B screen: each arm's last snapshot at matched CPU hours, against c2 on the reserved screen kingdoms
(results/holdout.json, 1,000 kingdoms x 2 seats), and B - A by a kingdom-pair bootstrap. Picks the start of run c3c:
the better arm if it scores >= 51.5% vs c2, else c2 itself.

    python experiments/ab_decide.py            # writes results/ab_decision.json, prints the chosen net and its nh
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
ARMS = {"c3a": 256, "c3b": 384}


def rows(run):
    with open(f"runs/{run}/stats.csv") as f:
        return [r for r in csv.DictReader(f) if r["cpu_hours"]]


def main():
    budget = min(float(rows(r)[-1]["cpu_hours"]) for r in ARMS)
    out = {"cpu_hours": round(budget, 3), "arms": {}}
    pairs = {}
    for run in ARMS:
        its = [int(r["iter"]) for r in rows(run) if float(r["cpu_hours"]) <= budget and int(r["iter"]) % 10 == 0
               and os.path.exists(f"runs/{run}/net_{r['iter']}.npy")]
        it = max(its)
        net = f"runs/{run}/net_{it}.npy"
        subprocess.run([sys.executable, "experiments/h2h.py", net, "c2", "--name", f"screen_{run}_{it}", "--stream",
                        "screen", "--manifest", "results/holdout.json", "--kingdoms", "1000", "--workers", "5"],
                       check=True, stdout=subprocess.DEVNULL)
        r = json.load(open(f"results/h2h_screen_{run}_{it}.json"))
        pairs[run] = np.array(r["pairs"])
        out["arms"][run] = {"net": net, "iter": it, "score": r["score"], "ci95": r["ci95"], "errors": r["errors"]}
    d = pairs["c3b"] - pairs["c3a"]
    bs = np.random.default_rng(0).choice(d, (4000, len(d))).mean(1)
    out["b_minus_a"] = {"mean": round(float(d.mean()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4),
                                                                   round(float(np.percentile(bs, 97.5)), 4)]}
    best = max(ARMS, key=lambda r: out["arms"][r]["score"])
    if out["arms"][best]["score"] >= 0.515:
        out["start"], out["nh"] = out["arms"][best]["net"], ARMS[best]
    else:
        out["start"], out["nh"] = "opponents/rl3_c2_2654.npy", 256
    json.dump(out, open("results/ab_decision.json", "w"), indent=1)
    print(out["start"], out["nh"])


if __name__ == "__main__":
    main()

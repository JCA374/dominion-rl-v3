"""Head to head on fresh kingdoms: net A against opponent B, both seats on each kingdom (argmax play), with a
kingdom-pair bootstrap interval. Streams: "screen" (hour-12 A/B), "late" (checkpoint choice), "promo" (sealed:
the final promotion only). Each stream's kingdoms are drawn from their own seed, never used in training or eval.

    python experiments/h2h.py runs/c3a/net_500.npy opponents/rl3_c2_2654.npy --name c3a_500_vs_c2 --stream screen
    python experiments/h2h.py A.npy ga --name x        # B may also be ga / champion / c1 / rlv2 / a bot name
Out: results/h2h_<name>.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

NAMED = {"champion": {"kind": "net", "path": "opponents/rl_r2_2200.npy"},
         "c1": {"kind": "net", "path": "opponents/rl3_c1_2300.npy"},
         "c2": {"kind": "net", "path": "opponents/rl3_c2_2654.npy"},
         "rlv2": {"kind": "net", "path": "opponents/rl_v2_z1h_1100.npy"},
         "ga": {"kind": "ga"}}
BOTS = ["Big Money", "Smithy-BM", "Witch-BM"]


def job(j):
    from rl.jobs import eval_chunk
    return eval_chunk(j)


def spec(s):
    if s in NAMED:
        return dict(NAMED[s], tag="B")
    if s in BOTS:
        return {"kind": "bot", "name": s, "tag": "B"}
    return {"kind": "net", "path": s, "tag": "B"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--name", required=True)
    ap.add_argument("--stream", default="screen")
    ap.add_argument("--kingdoms", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--manifest", default="", help="results/holdout.json: play its reserved stream (never trained on)")
    args = ap.parse_args()
    from rl.core import kingdom_for_bot, random_kingdom
    rng = random.Random(f"rl-v3 h2h {args.stream}")
    opp = spec(args.b)
    games = []
    if args.manifest:
        pick = json.load(open(args.manifest))["streams"][args.stream][:args.kingdoms]
        assert len(pick) == args.kingdoms, f"the manifest's {args.stream} stream has {len(pick)} kingdoms"
        for i, g in enumerate(pick):
            games += [{"kingdom": g["kingdom"], "seed": g["seed"], "seat": seat, "opp": opp, "i": i} for seat in (0, 1)]
    for i in range(0 if args.manifest else args.kingdoms):
        k = kingdom_for_bot(rng, args.b) if args.b in BOTS else random_kingdom(rng)
        s = rng.getrandbits(32)
        games += [{"kingdom": k, "seed": s, "seat": seat, "opp": opp, "i": i} for seat in (0, 1)]
    t0 = time.time()
    chunks = [games[i:i + 20] for i in range(0, len(games), 20)]
    with mp.Pool(args.workers) as pool:
        res = [r for part in pool.imap(job, [{"games": c, "agent": {"kind": "net", "path": args.a}, "nh": 256}
                                            for c in chunks]) for r in part]
    pts = np.array([r["points"] for r in res])
    pair = pts.reshape(-1, 2).mean(1)                         # one value per kingdom (both seats)
    bs = np.random.default_rng(0).choice(pair, (2000, len(pair))).mean(1)
    out = {"a": args.a, "b": args.b, "stream": args.stream, "manifest": args.manifest, "kingdoms": args.kingdoms, "games": len(res),
           "score": round(float(pts.mean()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4),
                                                         round(float(np.percentile(bs, 97.5)), 4)],
           "errors": int(sum(r["error"] for r in res)), "capped": int(sum(r["capped"] for r in res)),
           "pairs": [round(float(x), 3) for x in pair], "secs": round(time.time() - t0), "t": time.strftime("%Y-%m-%d %H:%M:%S")}
    os.makedirs("results", exist_ok=True)
    json.dump(out, open(f"results/h2h_{args.name}.json", "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()

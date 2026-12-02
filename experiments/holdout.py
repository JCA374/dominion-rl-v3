"""Reserved evaluation kingdoms for the c3 push: the h2h streams (screen 1,000, late 1,000, promo 2,000 kingdoms) minus
every kingdom the given runs have already trained on (replayed with train.make_games), written as an exclusion
manifest that later training reads (cfg exclude) and h2h.py plays (--manifest).

    python experiments/holdout.py c3a:105 c3b:41        # run:last iteration trained without the exclusion
Out: results/holdout.json {"kingdoms": [...], "streams": {name: [{"kingdom", "seed"}]}, "replayed": {...}}
"""
from __future__ import annotations

import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import train  # noqa: E402  (before rl.core, which puts az-v1/dominion-v1 with its own train.py on the path)

STREAMS = [("screen", 1000), ("late", 1000), ("promo", 2000)]


def trained(run, last):
    """Kingdom keys of run's training games for iterations 1..last (the stream make_games played)."""
    cfg = dict(train.CFG)
    cfg.update(json.load(open(f"runs/{run}/config.json")))
    ev = [json.loads(x) for x in open(f"runs/{run}/events.jsonl")]
    stage = next(e["index"] for e in ev if e["kind"] == "stage_start")
    snap = lambda it: os.path.join("runs", run, f"net_{it}.npy")      # noqa: E731
    snaps, keys = [snap(0)], set()
    for it in range(1, last + 1):
        for g in train.make_games(cfg, stage, it, run, snaps, snap(it - 1)):
            keys.add(",".join(sorted(g["kingdom"])))
        if it % cfg["snapshot_every"] == 0:
            snaps = (snaps + [snap(it)])[-cfg["snapshots"]:]
    return keys


def main():
    from rl.core import random_kingdom
    used, replayed = set(), {}
    for spec in sys.argv[1:]:
        run, last = spec.split(":")
        k = trained(run, int(last))
        replayed[run] = {"iterations": int(last), "kingdoms": len(k)}
        used |= k
    taken, streams, dropped = set(), {}, {}
    for name, n in STREAMS:
        rng = random.Random(f"rl-v3 h2h {name}")
        out, drop = [], 0
        while len(out) < n:
            k = random_kingdom(rng)
            s = rng.getrandbits(32)
            key = ",".join(sorted(k))
            if key in used or key in taken:
                drop += 1
                continue
            taken.add(key)
            out.append({"kingdom": k, "seed": s})
        streams[name], dropped[name] = out, drop
    json.dump({"kingdoms": sorted(taken), "streams": streams, "replayed": replayed, "dropped": dropped},
              open("results/holdout.json", "w"))
    print(json.dumps({"replayed": replayed, "dropped": dropped, "reserved": len(taken)}))


if __name__ == "__main__":
    main()

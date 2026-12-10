"""Evaluate named ensembles / single members from cached scores and append to the leaderboard.

Run: python research/t3_ensemble/evaluate_ens.py --names a,b,c --seeds 0 --nseeds 3 --tag screen
     (--names all-matching prefix with --prefix)
Leaderboard: results/leaderboard.json, {f"{tag}::{name}": aggregated metrics}; SUMMARY tables are built by
summary.py from it.
"""
import argparse
import json
import time

import ens_combine as C
import ens_core as E
from ensembles import ENS

LB = E.OUT / "leaderboard.json"


def run(names, seeds, n_seeds, tag, store_curves=False):
    for nm in names:
        t0 = time.time()
        rule, members = ENS[nm]
        try:
            per = C.evaluate(rule, members, seeds=seeds, n_seeds=n_seeds)
        except FileNotFoundError as e:
            print(f"skip {nm}: missing scores ({e.filename})", flush=True)
            continue
        a = C.agg(per)
        a.update(rule=rule, members=members, tag=tag, n_seeds=n_seeds)
        if store_curves:
            a["curves"] = [p["curves"] for p in per]
        E.lb_put(f"{tag}::{nm}", a)
        print(f"{nm:55s} clean {a['clean'][0]:.2f}±{a['clean'][1]:.2f} ({a['clean_AB'][0]:.2f}/{a['clean_BA'][0]:.2f}) "
              f"st {a['st_mean'][0]:.2f} p5 {a['st_p5'][0]:.2f} hold {a['hold'][0]:.2f} {a['verdicts']} "
              f"{a['mcnemar']} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", default="")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--nseeds", type=int, default=3)
    ap.add_argument("--tag", default="screen")
    ap.add_argument("--curves", action="store_true")
    a = ap.parse_args()
    names = [n for n in a.names.split(",") if n] + [n for n in ENS if a.prefix and n.startswith(a.prefix)]
    run(names, [int(s) for s in a.seeds.split(",")], a.nseeds, a.tag, a.curves)

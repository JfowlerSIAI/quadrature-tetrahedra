"""Many-start push on one (space, pattern) task, using the fast search_pattern path.

Starts are split into chunks with distinct seeds and run in parallel. Reports the
best residual, rejection reasons of exact solutions, and every valid solution
(deduplicated). Appends one JSON line per chunk and a summary line to --out.
"""

import argparse
import json
import sys
import time
from multiprocessing import Pool
import numpy as np

from mlcore import Space, generators_from_spec, invariant_equations, EquationSystem, orbit_types
from mlsearch import search_pattern, dedupe, parse_partitions

_G = {}


def setup(d, p, extras, criterion, pm=None):
    if pm:
        space = Space(d, pm=tuple(int(x) for x in pm.split(",")))
    else:
        space = Space(d, gens=generators_from_spec(d, p, parse_partitions(extras)))
    D, rows = invariant_equations(space, p - 2, criterion)
    _G.update(space=space, eqs=EquationSystem(d, D, rows), ot={o.name: o for o in orbit_types(d)})


def chunk(args):
    pattern, seed, starts, iters, penalty = args
    rng = np.random.default_rng(seed)
    prob, sols, best = search_pattern(_G["space"], _G["eqs"], pattern, _G["ot"], starts, rng, iters,
                                      penalty_delta=penalty)
    return {"seed": seed, "starts": starts, "best_residual2": float(best),
            "rejected": dict(search_pattern.last_reasons), "solutions": sols}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d", type=int, default=3)
    ap.add_argument("--p", type=int, required=True)
    ap.add_argument("--extras", type=str, default="")
    ap.add_argument("--pm", type=str, default="", help="Mulder U(p0,...,pd) instead of --extras")
    ap.add_argument("--pattern", type=str, required=True)
    ap.add_argument("--starts", type=int, default=20000)
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--seed0", type=int, default=100000)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--penalty", type=float, default=1e-4)
    ap.add_argument("--criterion", default="new")
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--out", type=str, required=True)
    a = ap.parse_args()
    pattern = [tuple(x) for x in json.loads(a.pattern)]
    jobs = [(pattern, a.seed0 + i, min(a.chunk, a.starts - i * a.chunk), a.iters, a.penalty)
            for i in range((a.starts + a.chunk - 1) // a.chunk)]
    t0 = time.time()
    best = np.inf
    reasons = {}
    sols = []
    with open(a.out, "a", encoding="utf-8") as f, \
            Pool(a.workers, initializer=setup, initargs=(a.d, a.p, a.extras, a.criterion, a.pm)) as pool:
        f.write(json.dumps({"header": {"d": a.d, "p": a.p, "extras": a.extras, "pm": a.pm, "pattern": pattern},
                            "command": " ".join(sys.argv)}) + "\n")
        for r in pool.imap_unordered(chunk, jobs):
            f.write(json.dumps(r) + "\n")
            best = min(best, r["best_residual2"])
            for k, v in r["rejected"].items():
                reasons[k] = reasons.get(k, 0) + v
            sols.extend(r["solutions"])
        sols = dedupe(sols)
        summ = {"summary": True, "starts": a.starts, "best_residual2": best, "rejected": reasons,
                "valid_distinct": len(sols), "seconds": round(time.time() - t0, 1)}
        f.write(json.dumps(summ) + "\n")
    print(json.dumps(summ))
    for s in sols:
        print("VALID min_weight", s["min_weight"], "unisolvence", s["unisolvence"])


if __name__ == "__main__":
    main()

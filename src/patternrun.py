"""Massive multi-start search on one (space, pattern), in parallel.

Each start: random node parameters -> variable-projection LM -> full LM polish
(optionally a penalized pass to move along a solution family into the feasible region).
Every start's final residual is recorded; every exact solution is saved with
its validity diagnostics (weights, positions, unisolvence), so plateaus and
infeasible exact solutions can be told apart.
"""

import argparse
import json
import sys
import time
from multiprocessing import Pool
import numpy as np

from mlcore import Space, generators_from_spec, invariant_equations, EquationSystem, orbit_types
from mlsearch import (trace_counts, enumerate_patterns, Problem, canonicalize, VarPro, Penalized, lm,
                      full_from_varpro, unisolvence, min_pair_dist, parse_partitions)

_G = {}


def setup(spec):
    d, p = spec["d"], spec["p"]
    if spec.get("pm"):
        space = Space(d, pm=tuple(spec["pm"]))
    else:
        space = Space(d, gens=generators_from_spec(d, p, parse_partitions(spec.get("extras", ""))))
    D, rows = invariant_equations(space, p - 2, spec.get("criterion", "new"))
    eqs = EquationSystem(d, D, rows)
    ot = {o.name: o for o in orbit_types(d)}
    orbits = [ot[n] for n, k in spec["pattern"] for _ in range(k)]
    _G.update(space=space, prob=Problem(eqs, orbits), spec=spec)


def one_start(seed):
    space, prob, spec = _G["space"], _G["prob"], _G["spec"]
    rng = np.random.default_rng(seed)
    t0 = prob.random_start(rng)[:prob.np]
    t, fv = lm(VarPro(prob), t0, iters=spec.get("iters", 1500))
    z = full_from_varpro(prob, t)
    z, f = lm(prob, z, iters=100)
    out = {"seed": int(seed), "residual2": float(f)}
    if f < 1e-24:
        ok, why = prob.valid(z)
        if not ok and prob.nunk > prob.neq and spec.get("penalty", 0) > 0:
            z2, _ = lm(Penalized(prob, spec["penalty"]), z, iters=800)
            z3, f3 = lm(prob, z2, iters=100)
            if f3 < 1e-24:
                z, f = z3, f3
                ok, why = prob.valid(z)
                out["residual2"] = float(f)
                out["penalized"] = True
        z = canonicalize(prob, z)
        nodes, W = prob.nodes(z)
        ts, w = prob.split(z)
        out.update({"valid": ok, "why": why, "min_weight_times_n": float(w.min() * len(W)),
                    "unisolvence": float(unisolvence(space, nodes)),
                    "min_dist": float(min_pair_dist(nodes)),
                    "params": [list(map(float, x)) for x in ts], "weights": list(map(float, w)),
                    "reps": [list(map(float, o.rep(x))) for o, x in zip(prob.orbits, ts)]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d", type=int, default=3)
    ap.add_argument("--p", type=int, required=True)
    ap.add_argument("--pm", type=str)
    ap.add_argument("--extras", type=str, default="")
    ap.add_argument("--pattern", type=str, required=True, help='JSON, e.g. [["V",1],["E",2]]')
    ap.add_argument("--starts", type=int, default=1000)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--penalty", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--out", type=str, required=True)
    a = ap.parse_args()
    spec = {"d": a.d, "p": a.p, "pm": [int(x) for x in a.pm.split(",")] if a.pm else None,
            "extras": a.extras, "pattern": json.loads(a.pattern), "iters": a.iters, "penalty": a.penalty}
    setup(spec)
    prob = _G["prob"]
    t0 = time.time()
    hist = {}
    nexact = nvalid = 0
    with open(a.out, "a") as f, Pool(a.workers, initializer=setup, initargs=(spec,)) as pool:
        f.write(json.dumps({"header": spec, "dim": _G["space"].dim, "unknowns": prob.nunk,
                            "equations": prob.neq, "command": " ".join(sys.argv)}) + "\n")
        for i, r in enumerate(pool.imap_unordered(one_start, range(a.seed0, a.seed0 + a.starts), chunksize=2)):
            b = int(np.floor(np.log10(max(r["residual2"], 1e-40))))
            hist[b] = hist.get(b, 0) + 1
            if "valid" in r:
                nexact += 1
                f.write(json.dumps(r) + "\n")
                f.flush()
                good = r["valid"] and r["unisolvence"] > 1e-10
                nvalid += good
                print(f"exact seed={r['seed']} valid={r['valid']}{r['why']} uni={r['unisolvence']:.2g} "
                      f"minw*n={r['min_weight_times_n']:.3g}", flush=True)
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{a.starts} {time.time() - t0:.0f}s exact={nexact} valid={nvalid}", flush=True)
        f.write(json.dumps({"summary": True, "starts": a.starts, "exact": nexact, "valid": nvalid,
                            "log10_residual2_histogram": dict(sorted(hist.items())),
                            "seconds": round(time.time() - t0, 1)}) + "\n")
    print("histogram log10(res2):", dict(sorted(hist.items())))
    print(f"exact={nexact} valid={nvalid} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

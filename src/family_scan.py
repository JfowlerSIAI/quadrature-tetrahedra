"""Trace a one-parameter solution family and evaluate the CFL measure along it.

Starting from a found solution, one node parameter (--col, default 0) is stepped;
the remaining unknowns are corrected by Newton on the square system. At each
point: validity (weights, positions), unisolvence, and lambda_max * h^2 on the
N=1 Kuhn mesh. Stops a direction when Newton fails or validity is lost
(--keep-invalid continues through invalid stretches).
"""

import argparse
import json
import numpy as np

from mlcore import Space, generators_from_spec, invariant_equations, EquationSystem, orbit_types
from mlsearch import Problem, parse_partitions, unisolvence
from fem_test import reference_matrices, assemble


def newton_fixed(prob, z, col, iters=30):
    free = [c for c in range(prob.nunk) if c != col]
    for _ in range(iters):
        R, J = prob.residual_jac(z)
        if np.abs(R).max() < 1e-14:
            return z, True
        dz = np.linalg.lstsq(J[:, free], -R, rcond=None)[0]
        z = z.copy()
        z[free] += dz
    R, _ = prob.residual_jac(z)
    return z, np.abs(R).max() < 1e-12


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("seed", type=int)
    ap.add_argument("--col", type=int, default=0)
    ap.add_argument("--step", type=float, default=0.002)
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--keep-invalid", action="store_true")
    ap.add_argument("--out", type=str)
    a = ap.parse_args()
    head = sol = None
    for line in open(a.file):
        r = json.loads(line)
        if "header" in r and isinstance(r["header"], dict) and "pattern" in r["header"]:
            head = r["header"]
        if r.get("seed") == a.seed and "weights" in r:
            sol = r
    d, p = head["d"], head["p"]
    space = Space(d, pm=tuple(head["pm"])) if head.get("pm") else \
        Space(d, gens=generators_from_spec(d, p, parse_partitions(head.get("extras", ""))))
    D, rows = invariant_equations(space, p - 2)
    prob = Problem(EquationSystem(d, D, rows), [o for n, k in head["pattern"]
                                                for o in [{x.name: x for x in orbit_types(d)}[n]] * k])
    z0 = np.array([x for t in sol["params"] for x in t] + sol["weights"])
    out = []
    for direction in (+1, -1):
        z = z0.copy()
        for k in range(a.max_steps + 1):
            if k:
                zt = z.copy()
                zt[a.col] += direction * a.step
                zt, ok = newton_fixed(prob, zt, a.col)
                if not ok:
                    print(f"dir {direction}: Newton failed at step {k}")
                    break
                z = zt
            valid, why = prob.valid(z)
            if valid and not all(o.check(t) for o, t in zip(prob.orbits, prob.split(z)[0])):
                valid, why = False, "position"  # past t = 1/2 an E orbit only repeats the curve mirrored
            X, W = prob.nodes(z)
            u = unisolvence(space, X)
            rec = {"t": float(z[a.col]), "valid": bool(valid and u > 1e-13), "why": why,
                   "min_weight_times_n": float(W.min() * len(W)), "unisolvence": float(u)}
            if rec["valid"]:
                Sl = reference_matrices(space, X, W)
                K, M, _ = assemble(1, X, W, Sl)
                s = 1 / np.sqrt(M)
                rec["lambda_max_h2_N1"] = float(np.linalg.eigvalsh(K * s[:, None] * s[None, :])[-1])
            ts, w = prob.split(z)
            rec["params"] = [list(map(float, t)) for t in ts]
            rec["weights"] = list(map(float, w))
            out.append(rec)
            print(json.dumps({k2: v for k2, v in rec.items() if k2 not in ("params", "weights")}), flush=True)
            if not rec["valid"] and not a.keep_invalid and k:
                break
            if k == 0 and direction == -1:
                pass
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    v = [r for r in out if "lambda_max_h2_N1" in r]
    if v:
        b = min(v, key=lambda r: r["lambda_max_h2_N1"])
        print("best along family:", {k: b[k] for k in ("t", "lambda_max_h2_N1", "min_weight_times_n")})


if __name__ == "__main__":
    main()

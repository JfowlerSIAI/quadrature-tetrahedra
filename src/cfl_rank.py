"""Rank the valid solutions of a patternrun file by a CFL measure.

For each valid, unisolvent exact solution: build the element, assemble the
Dirichlet Laplacian on the Kuhn mesh with N cubes per side, and report
lambda_max(M^-1 K) * h^2 (smaller = larger stable time step) and the lambda_1 error.
"""

import argparse
import json
import numpy as np

from mlcore import Space, generators_from_spec, orbit_types
from mlsearch import parse_partitions
from fem_test import reference_matrices, assemble


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--N", type=int, default=2)
    ap.add_argument("--out", type=str)
    a = ap.parse_args()
    head = None
    sols = []
    for line in open(a.file):
        r = json.loads(line)
        if "header" in r and isinstance(r["header"], dict) and "pattern" in r["header"]:
            head = r["header"]
        elif r.get("valid") and "why" in r and r["unisolvence"] > 1e-13:
            sols.append(r)
    d, p = head["d"], head["p"]
    space = Space(d, pm=tuple(head["pm"])) if head.get("pm") else \
        Space(d, gens=generators_from_spec(d, p, parse_partitions(head.get("extras", ""))))
    ot = {o.name: o for o in orbit_types(d)}
    orbits = [ot[n] for n, k in head["pattern"] for _ in range(k)]
    # dedupe by weights
    uniq = []
    for s in sols:
        if not any(np.allclose(sorted(s["weights"]), sorted(u["weights"]), atol=1e-9) for u in uniq):
            uniq.append(s)
    print(f"{len(sols)} valid solutions, {len(uniq)} distinct")
    rows = []
    for s in uniq:
        X, W = [], []
        for o, t, w in zip(orbits, s["params"], s["weights"]):
            pts = o.points(np.array(t))
            X.append(pts)
            W.extend([w] * len(pts))
        X, W = np.vstack(X), np.array(W)
        Sl = reference_matrices(space, X, W)
        K, M, _ = assemble(a.N, X, W, Sl)
        sc = 1 / np.sqrt(M)
        ev = np.linalg.eigvalsh(K * sc[:, None] * sc[None, :])
        err = abs(ev[0] - 3 * np.pi ** 2) / (3 * np.pi ** 2)
        row = {"seed": s["seed"], "lambda_max_h2": ev[-1] / a.N ** 2, "lambda1_rel_err": err,
               "min_weight_times_n": s["min_weight_times_n"], "unisolvence": s["unisolvence"]}
        rows.append(row)
        print(json.dumps(row), flush=True)
    rows.sort(key=lambda r: r["lambda_max_h2"])
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)
    print("best:", rows[0] if rows else None)


if __name__ == "__main__":
    main()

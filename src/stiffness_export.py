"""Write a stiffness rule (from stiffness_elim or stiffness_search output) as a rule JSON.

  python src/stiffness_export.py results/stiffness/elim_ML4n72.json --name ML4n72-stiffness-q54 [--index -1]
  python src/stiffness_export.py results/stiffness/stiff_ML4n72.json --search --index 0 --name ...
"""

import argparse
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlcore import orbit_types
from stiffness_search import INTERIOR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--name", required=True)
    ap.add_argument("--index", type=int, default=-1)
    ap.add_argument("--search", action="store_true", help="src is stiffness_search output")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    d = json.load(open(a.src))
    ot = {o.name: o for o in orbit_types(3)}
    if a.search:
        r = [x for x in d["rules"] if x.get("c7")][a.index]
        names = [n for k, n in zip(r["K"], INTERIOR) for _ in range(k)]
        orbits = list(zip(names, r["params"], r["weights"]))
    else:
        orbits = d["steps"][a.index]["orbits"]
    P, Wt, reps = [], [], []
    for name, t, w in orbits:
        pts = ot[name].points(np.array(t, dtype=float))
        P.append(pts)
        Wt += [w] * len(pts)
        reps.append({"type": name, "size": len(pts), "representative": list(map(float, ot[name].rep(np.array(t, dtype=float)))),
                     "weight_volume1": float(w)})
    P = np.vstack(P)
    out = {"name": a.name, "element": d["element"], "criterion":
           "Geevers et al. 2019 C6-C8: positive weights, spurious-free, exact on P_{p-1} x DU",
           "D": d["D"], "invariant_equations": d["neq"], "points": int(len(Wt)),
           "source": a.src + (f" ({a.note})" if a.note else ""),
           "orbits": reps, "points_barycentric": P.tolist(), "weights_volume1": Wt}
    path = os.path.join(os.path.dirname(a.src), a.name + ".json")
    json.dump(out, open(path, "w"), indent=1)
    print(path, len(Wt), "points")


if __name__ == "__main__":
    main()

"""Independent verification of a found element (does not use the invariant equations).

Checks, using all nodes and the full (unsymmetrized) spaces:
  1. exactness: Q(u q) = integral(u q) for every basis monomial u of U and every
     monomial q of P_{p-2}; reports the max relative error,
  2. unisolvence: singular-value ratio of the generalized Vandermonde of U at the
     nodes, compared with the same pattern at random generic positions,
  3. face conformity: the face trace space is unisolvent on the nodes of one face,
  4. positivity margins: min weight, min barycentric coordinate of non-structural zeros,
     min node distance.
"""

import argparse
import json
import numpy as np

from mlcore import Space, generators_from_spec, monomials, simplex_integral, orbit_types, face_space
from mlsearch import Problem, parse_partitions, min_pair_dist, unisolvence


def load(path, seed):
    head = None
    for line in open(path):
        r = json.loads(line)
        if "header" in r and isinstance(r["header"], dict) and "pattern" in r["header"]:
            head = r
        if r.get("seed") == seed and "weights" in r:
            return head, r
    raise SystemExit("seed not found")


def build(head):
    h = head["header"]
    d, p = h["d"], h["p"]
    if h.get("pm"):
        space = Space(d, pm=tuple(h["pm"]))
    else:
        space = Space(d, gens=generators_from_spec(d, p, parse_partitions(h.get("extras", ""))))
    ot = {o.name: o for o in orbit_types(d)}
    orbits = [ot[n] for n, k in h["pattern"] for _ in range(k)]
    return space, orbits, d, p


def nodes_weights(orbits, params, weights):
    P, W = [], []
    for o, t, w in zip(orbits, params, weights):
        pts = o.points(np.array(t))
        P.append(pts)
        W.extend([w] * len(pts))
    return np.vstack(P), np.array(W)


def exactness(space, p, X, W):
    d = space.d
    worst = 0.0
    for a in space.basis:
        for g in monomials(p - 2, d + 1):
            e = tuple(x + y for x, y in zip(a, g))
            exact = float(simplex_integral(e, d))
            q = W @ np.prod(X ** np.array(e, dtype=float), axis=1)
            worst = max(worst, abs(q - exact) / exact)
    return worst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("seed", type=int)
    a = ap.parse_args()
    head, r = load(a.file, a.seed)
    space, orbits, d, p = build(head)
    X, W = nodes_weights(orbits, r["params"], r["weights"])
    print(f"nodes {len(W)} = dim U {space.dim}; sum of weights {W.sum():.16f}")
    print(f"exactness on U x P_{p - 2}: max relative error {exactness(space, p, X, W):.2e}")
    u = unisolvence(space, X)
    rng = np.random.default_rng(0)
    base = []
    prob = Problem.__new__(Problem)
    from mlcore import generic_params
    for _ in range(20):
        Xr, _ = nodes_weights(orbits, [generic_params(o, rng) for o in orbits], [1] * len(orbits))
        base.append(unisolvence(space, Xr))
    print(f"unisolvence ratio {u:.3e}; random same-pattern baseline median {np.median(base):.3e}, "
          f"min {min(base):.3e}")
    # face: nodes with last coordinate 0
    F = face_space(space)
    face = X[np.abs(X[:, -1]) < 1e-14][:, :-1]
    if len(face) == F.dim:
        uf = unisolvence(F, face)
        print(f"face trace: dim {F.dim}, face nodes {len(face)}, unisolvence ratio {uf:.3e}")
    else:
        print(f"face trace: dim {F.dim} but {len(face)} face nodes -> NOT conforming")
    reps = [o.rep(np.array(t)) for o, t in zip(orbits, r["params"])]
    mincoord = min(min(v for v in rep if v > 1e-14) for rep in reps)
    print(f"min weight {W.min():.4e} (x n = {W.min() * len(W):.4f}); min positive barycentric coord "
          f"{mincoord:.4e}; min node distance {min_pair_dist(X):.4e}")


if __name__ == "__main__":
    main()

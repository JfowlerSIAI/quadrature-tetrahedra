"""Rigorous unisolvence check over a certified box (exact rational interval arithmetic).

For the element space U and the node set (enclosed by the Krawczyk box from certify.py),
build the generalized Vandermonde V(X) as an interval matrix and an approximate inverse
R of V(y) (floats, converted exactly to rationals). If ||I - R V(X)||_inf < 1, every
matrix in V(X) is nonsingular, so the true node set is unisolvent for U. The same test
is run for the face trace space on the nodes of one face (conformity).
"""

import argparse
import json
from fractions import Fraction
from itertools import permutations
import numpy as np

from mlcore import Space, generators_from_spec, orbit_types, face_space
from mlsearch import parse_partitions
from certify import Iv


def nodes_box(head, hp, radius):
    d = head["d"]
    ot = {o.name: o for o in orbit_types(d)}
    orbits = [ot[n] for n, k in head["pattern"] for _ in range(k)]
    fr = lambda v: Fraction(v).limit_denominator(1000)
    frozen = set(hp.get("frozen_columns", []))
    pts_iv, pts_mid = [], []
    col = 0
    for o, t in zip(orbits, hp["params"]):
        tv = []
        for v in t:
            q = Fraction(v)
            tv.append(Iv(q) if col in frozen else Iv(q - radius, q + radius))
            col += 1
        rep = []
        for c in range(d + 1):
            acc = Iv(fr(o.b[c]))
            for j in range(o.nparams):
                if o.A[c, j]:
                    acc = acc + tv[j] * fr(o.A[c, j])
            rep.append(acc)
        mid = [float((x.lo + x.hi) / 2) for x in rep]
        seen = set()
        for perm in permutations(range(d + 1)):
            key = tuple(round(mid[i], 12) for i in perm)
            if key in seen:
                continue
            seen.add(key)
            pts_iv.append([rep[i] for i in perm])
            pts_mid.append([mid[i] for i in perm])
    return pts_iv, np.array(pts_mid)


def check(space, pts_iv, pts_mid, label):
    basis = space.basis
    n = len(basis)
    assert len(pts_iv) == n, (label, len(pts_iv), n)
    V = [[None] * n for _ in range(n)]
    for i, x in enumerate(pts_iv):
        pw = {}
        for k, a in enumerate(basis):
            v = Iv(Fraction(1))
            for c, e in enumerate(a):
                if e:
                    if (c, e) not in pw:
                        pw[(c, e)] = x[c].pow(e)
                    v = v * pw[(c, e)]
            V[i][k] = v
    Vm = np.array([[float((V[i][k].lo + V[i][k].hi) / 2) for k in range(n)] for i in range(n)])
    R = np.linalg.inv(Vm)
    Rq = [[Fraction(float(v)) for v in row] for row in R]
    norm = Fraction(0)
    for i in range(n):
        row_sum = Fraction(0)
        for j in range(n):
            s = Iv(Fraction(0))
            for k in range(n):
                if Rq[i][k]:
                    s = s + V[k][j] * Rq[i][k]
            e = Iv(Fraction(int(i == j))) - s
            row_sum += e.mag()
        norm = max(norm, row_sum)
    ok = norm < 1
    print(f"{label}: n = {n}, ||I - R V(X)||_inf <= {float(norm):.3e}  ->  nonsingular: {ok}", flush=True)
    return ok, float(norm)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("hiprec")
    ap.add_argument("--radius", type=str, default="1e-30")
    ap.add_argument("--out", type=str)
    a = ap.parse_args()
    head = None
    for line in open(a.source, encoding="utf-8"):
        r = json.loads(line)
        if "header" in r and isinstance(r["header"], dict) and "pattern" in r["header"]:
            head = r["header"]
            break
    hp = json.load(open(a.hiprec, encoding="utf-8"))
    d, p = head["d"], head["p"]
    space = Space(d, pm=tuple(head["pm"])) if head.get("pm") else \
        Space(d, gens=generators_from_spec(d, p, parse_partitions(head.get("extras", ""))))
    pts_iv, mid = nodes_box(head, hp, Fraction(a.radius))
    ok_u, nu = check(space, pts_iv, mid, "element space U")
    F = face_space(space)
    face_idx = [i for i in range(len(pts_iv)) if pts_iv[i][-1].lo == 0 and pts_iv[i][-1].hi == 0]
    ok_f, nf = check(F, [pts_iv[i][:-1] for i in face_idx], mid[face_idx][:, :-1], "face trace")
    if a.out:
        json.dump({"unisolvent": ok_u, "norm_U": nu, "face_unisolvent": ok_f, "norm_face": nf,
                   "radius": a.radius}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

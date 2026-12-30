"""Rigorous existence proof (arb balls) of a mass-lumped tetrahedron with a free space (F33).

Theorem. Let (X, w) be an S4-invariant rule with distinct nodes, w > 0, exact on P_{2p-2}, such that
 (a) all four vertices are nodes, every closed edge holds at least p + 1 nodes and every closed face / the cell determines P_p (P_p injective on the nodes).
Then there is an S4-invariant space U of polynomials, P_p in U, dim U = #nodes, unisolvent on the nodes, with C0-conforming
face traces (the trace on a face is determined by that face's nodes) and Q(u q) = int(u q) for u in U, q in P_{p-2}.
Proof. Edges: Lagrange interpolation, agreeing at the shared vertex nodes. Face: write nodal data v = P_p|_F a + Q b (orthogonal split); extend P_p|_F a by the
polynomial itself and Q b by its edge traces plus a face bubble x0 x1 x2 r interpolating the interior face nodes (r of high
degree separates distinct points). Cell: the same split; the bubble part b(x) r must match the interior nodes and the moments
int(u q) = Q(u q). These functionals are linearly independent on b(x) P_k for large k (no nonzero polynomial density is a
finite sum of point masses), so r exists; for data of P_p the polynomial itself works because the rule is exact on P_{2p-2}.
Every solution set is affine and S4-stable, so averaging makes the extension equivariant.

What is computed here: a Krawczyk box for the rule (the solution family is cut by freezing as many unknowns as it has
dimensions), positivity and distinctness on the box, and the ranks in (a) by a nonsingular square minor.
usage: certify_freespace.py FILE.jsonl --pattern "Ep Ep F3 F3 I4 I4 I12" [--index 0] --p 5 --out CERT.json
"""
import argparse, json
from fractions import Fraction
from itertools import permutations
import numpy as np
from flint import arb, arb_mat, ctx
from mlcore import monomials, simplex_integral
from freespace_search import ORB, inv_exps


def sym_moments(d):
    """exact integrals (volume 1) of e2^a e3^b e4^c."""
    E = {k: {m: 1 for m in monomials(k, 4) if max(m) == 1} for k in (2, 3, 4)}

    def mul(P, Q):
        R = {}
        for a, u in P.items():
            for b, v in Q.items():
                k = tuple(i + j for i, j in zip(a, b)); R[k] = R.get(k, 0) + u * v
        return R
    out = []
    for e in inv_exps(d):
        P = {(0, 0, 0, 0): 1}
        for k, q in zip((2, 3, 4), e):
            for _ in range(q): P = mul(P, E[k])
        out.append(sum(Fraction(v) * Fraction(simplex_integral(m, 3)) for m, v in P.items()))
    return out


def q2a(q): return arb(q.numerator) / arb(q.denominator)


class System:
    def __init__(self, orbits, p):
        self.names = [o for o, _, _ in orbits]; self.ex = inv_exps(2 * p - 2); self.I = [q2a(v) for v in sym_moments(2 * p - 2)]

    def coords(self, name, c):
        """class values c (all but the last) -> 4 barycentric coordinates, and d/dc rows."""
        nl, idx = ORB[name][2], ORB[name][3]; mult = [idx.count(j) for j in range(nl)]
        last = (1 - sum((m * v for m, v in zip(mult, c)), arb(0))) / mult[-1]
        val = list(c) + [last]; x = [val[i] if i >= 0 else arb(0) for i in idx]
        D = [[arb(1) if i == l else (arb(-mult[l]) / mult[-1] if i == nl - 1 else arb(0)) if i >= 0 else arb(0) for i in idx] for l in range(nl - 1)]
        return x, D

    def FJ(self, z):
        n = len(z); F = [-v for v in self.I]; J = [[arb(0)] * n for _ in self.ex]; k = 0
        for name in self.names:
            size, nl = ORB[name][1], ORB[name][2]; w = z[k] * size; x, D = self.coords(name, z[k + 1:k + nl])
            ot = lambda j: [x[i] for i in range(4) if i != j]
            e = [sum((x[i] * x[j] for i in range(4) for j in range(i)), arb(0)), sum((r[0] * r[1] * r[2] for r in map(ot, range(4))), arb(0)), x[0] * x[1] * x[2] * x[3]]
            de = [[r[0] + r[1] + r[2] for r in map(ot, range(4))], [r[0] * r[1] + r[0] * r[2] + r[1] * r[2] for r in map(ot, range(4))], [r[0] * r[1] * r[2] for r in map(ot, range(4))]]
            for i, a in enumerate(self.ex):
                g = e[0] ** a[0] * e[1] ** a[1] * e[2] ** a[2]; F[i] += w * g; J[i][k] = size * g
                dg = [a[q] * (e[q] ** (a[q] - 1) if a[q] else arb(0)) * e[(q + 1) % 3] ** a[(q + 1) % 3] * e[(q + 2) % 3] ** a[(q + 2) % 3] for q in range(3)]
                for l in range(nl - 1):
                    J[i][k + 1 + l] = w * sum((dg[q] * sum((de[q][j] * D[l][j] for j in range(4)), arb(0)) for q in range(3)), arb(0))
            k += nl
        return F, J


def certify(orbits, p, radius="1e-40", prec=320):
    ctx.prec = prec
    S = System(orbits, p); z = []
    for o, w, x in orbits:
        idx, nl = ORB[o][3], ORB[o][2]; z += [w] + [x[idx.index(j)] for j in range(nl - 1)]
    z = [arb(v) for v in z]; m = len(S.ex)
    J = np.array([[float(v.mid()) for v in r] for r in S.FJ(z)[1]])
    J = J / np.abs(J).max(1)[:, None]
    from scipy.linalg import qr
    sc = np.maximum(np.abs([float(v.mid()) for v in z]), 1e-3); free = sorted(qr(J * sc, pivoting=True)[2][:m]); fixed = [i for i in range(len(z)) if i not in free]
    mid = lambda v: v.mid()
    sub = lambda J: arb_mat([[r[i] for i in free] for r in J])
    for _ in range(12):
        F, J = S.FJ(z); Jm = arb_mat([[mid(v) for v in row] for row in sub(J).tolist()])
        d = Jm.solve(arb_mat([[mid(v)] for v in F]))
        for a, i in enumerate(free): z[i] = mid(z[i] - d[a, 0])
    r = arb(0, radius); X = list(z)
    for i in free: X[i] = z[i] + r
    F = arb_mat([[v] for v in S.FJ(z)[0]]); C = arb_mat([[mid(v) for v in row] for row in Jm.inv().tolist()]); JX = sub(S.FJ(X)[1])
    E = arb_mat(m, m, [int(i == j) for i in range(m) for j in range(m)]) - C * JX
    K = -(C * F) + E * arb_mat([[r]] * m); kr = all(r.contains_interior(K[i, 0]) for i in range(m))
    # box -> nodes
    k, reps_, wpos = 0, [], True
    pts, face = [], []
    for o in S.names:
        nl, idx = ORB[o][2], ORB[o][3]; w = X[k]; wpos &= bool(w > 0); x, _ = S.coords(o, X[k + 1:k + nl]); reps_.append((o, x))
        wpos &= all(bool(x[i] > 0) for i in range(4) if idx[i] >= 0)
        for g in {tuple(idx[i] for i in g): g for g in permutations(range(4))}.values():
            pts.append([x[i] for i in g]); 
            if idx[g[3]] < 0: face.append(len(pts) - 1)
        k += nl
    dist = all(any(not (a - b).contains(0) for a, b in zip(P, Q)) for i, P in enumerate(pts) for Q in pts[:i])
    edge = min(sum(1 for q in pts if q[a].is_zero() and q[b].is_zero()) for a in range(4) for b in range(a))

    def rank_ok(P, nv):
        ms = monomials(p, nv); V = [[_mon(q, m) for m in ms] for q in P]
        Vf = np.array([[float(v.mid()) for v in r] for r in V]); piv = qr((Vf / np.abs(Vf).max(0)).T, pivoting=True)[2][:len(ms)]
        A = arb_mat([V[i] for i in piv]); B = arb_mat([[mid(v) for v in r] for r in A.tolist()]).inv(); B = arb_mat([[mid(v) for v in r] for r in B.tolist()]); n = len(ms)
        R = (arb_mat(n, n, [int(i == j) for i in range(n) for j in range(n)]) - B * A).tolist()
        return max(float(sum((abs(v) for v in r), arb(0)).upper()) for r in R) < 1  # |I - BA|_inf < 1 => A nonsingular
    out = dict(p=p, n=len(pts), pattern=S.names, krawczyk=kr, radius=radius, positive=bool(wpos), distinct=dist, nodes_per_closed_edge=edge, face_nodes=len(face),
               face_Pp_injective=rank_ok([pts[i][:3] for i in face], 3), cell_Pp_injective=rank_ok(pts, 4), frozen=[int(i) for i in fixed],
               unknowns=[v.mid().str(45, radius=False) for v in z])
    out["proven"] = bool(kr and wpos and dist and "V" in S.names and edge >= p + 1 and out["face_Pp_injective"] and out["cell_Pp_injective"])
    return out


def _mon(q, m):
    v = arb(1)
    for a, b in zip(q, m): v = v * a ** b
    return v


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--pattern"); ap.add_argument("--index", type=int, default=0); ap.add_argument("--p", type=int); ap.add_argument("--out"); a = ap.parse_args()
    R = [json.loads(l) for l in open(a.file)]; r = next(r for r in sorted(R, key=lambda r: r.get("f", 0)) if " ".join(r["pattern"][1:]) == a.pattern)
    c = certify(r["orbits"] if "orbits" in r else r["sols"][a.index]["orbits"], a.p)
    print({k: v for k, v in c.items() if k != "unknowns"})
    if a.out: json.dump(c, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

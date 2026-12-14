"""Stiffness-rule tools (C6-C8, F17-F23) for an element whose space comes from spaceopt.py (F24/F25).

A spaceopt space is given by float rows U (n x nm) over the degree-D homogeneous monomials. Here it is wrapped as
a "space" whose basis is the nm monomials and whose 40-digit Lagrange coefficients are C' = U^T V^-1 (nm x n,
space_hp.lagrange_monomial_coeffs), so stiffness_family.lagrange_gradients_dd and bloch_hp.BlochHP work unchanged.

C8 (exact on P_{p-1} x DU) has float coefficients for such a space: the symmetrized vectors of all products
(d/dl_i - d/dl_3) u_k * l^q are formed in float and their row space is taken by SVD (rank at 1e-10 relative).
The rows are orthonormal combinations of the m_lambda, so EquationSystem's residuals are well scaled.

  python src/stiffness_space.py count ELEMENT.json SPACE.json          # C8 rank vs a full degree-(D-1+p-1) rule
  python src/stiffness_space.py verify ELEMENT.json SPACE.json RULE.json  # C6-C8 of the rule for the space
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
import pickle
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlcore import monomials, partition_of, n_distinct_perms

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


class FloatSpace:
    """basis: the degree-D monomials (what the dd gradient code iterates over); U: (n, nm) rows; dim = n."""

    def __init__(self, path):
        d = json.load(open(path))
        self.path = path
        self.U = np.array(d["space_rows_homog_D"])
        self.mons = [tuple(m) for m in d["monomials"]]
        self.basis = self.mons
        self.D = sum(self.mons[0])
        self.P = self.D
        self.dim = self.U.shape[0]

    def tag(self):
        from space_hp import space_tag
        return space_tag(self.path, self.U)


def lagrange_coeffs(space, X):
    """(Chi, Clo) (nm, n): phi_j = sum_m C'[m, j] x^m, cached by the space's content hash."""
    from space_hp import lagrange_monomial_coeffs
    cpath = os.path.join(ROOT, "scratch", f"lagCm_{space.tag()}.pkl")
    if os.path.exists(cpath):
        return pickle.load(open(cpath, "rb"))
    C = lagrange_monomial_coeffs(X, space.U, space.mons)
    pickle.dump(C, open(cpath, "wb"))
    return C


def c8_rows(space, p, tol=1e-10):
    """(Dc, rows): the C8 invariant equations as dicts {partition: float}, Dc = D - 1 + p - 1."""
    Dc = space.D - 1 + p - 1
    parts = sorted({partition_of(e) for e in monomials(Dc, 4)})
    pidx = {lam: i for i, lam in enumerate(parts)}
    qs = list(monomials(p - 1, 4))
    vecs = []
    for u in space.U:
        for i in range(3):
            # g = (d/dl_i - d/dl_3) u, homogeneous of degree D - 1
            g = {}
            for m, c in zip(space.mons, u):
                if not c:
                    continue
                for k, s in ((i, 1.0), (3, -1.0)):
                    if m[k]:
                        e = list(m)
                        e[k] -= 1
                        e = tuple(e)
                        g[e] = g.get(e, 0.0) + s * c * m[k]
            for q in qs:
                v = np.zeros(len(parts))
                for e, c in g.items():
                    f = tuple(x + y for x, y in zip(e, q))
                    v[pidx[partition_of(f)]] += c / n_distinct_perms(f)
                vecs.append(v)
    A = np.array(vecs)
    A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-300)
    _, s, vt = np.linalg.svd(A, full_matrices=False)
    r = int((s > tol * s[0]).sum())
    rows = [{lam: float(x) for lam, x in zip(parts, row) if abs(x) > 1e-15} for row in vt[:r]]
    return Dc, rows, s, len(parts)


def equations(space, p):
    cpath = os.path.join(ROOT, "scratch", f"stiff_c8_{space.tag()}.pkl")
    if os.path.exists(cpath):
        return pickle.load(open(cpath, "rb"))
    Dc, rows, s, nparts = c8_rows(space, p)
    if len(rows) == nparts:  # C8 = full degree-Dc exactness: use the exact rational rows (one per partition)
        from fractions import Fraction
        rows = [{lam: Fraction(1)} for lam in sorted({partition_of(e) for e in monomials(Dc, 4)})]
    pickle.dump((Dc, rows), open(cpath, "wb"))
    return Dc, rows


def gradient_matrix(space, X):
    """(3 nq, n): d/dxi_a of the space's rows (not the Lagrange basis) at the points."""
    from stiffness_search import gradient_matrix as gm

    class _B:
        basis = space.mons
    return gm(_B, X) @ space.U.T


def verify(element, space_path, rule_path):
    """C6 (weights, positions), C8 (the space's C8 rows, evaluated by the rule), C7 (gradient nullity 1)."""
    from fem_test import load_element
    from stiffness_verify import load_rule
    from stiffness_search import spurious_free
    from mlcore import EquationSystem
    p = load_element(element)[0]["degree"]
    sp = FloatSpace(space_path)
    _, Xq, Wq = load_rule(rule_path)
    Dc, rows, s, nparts = c8_rows(sp, p)
    eqs = EquationSystem(3, Dc, rows)
    vals = eqs.msym(Xq)[0]  # (nq, nparts) m_lambda at the points
    res = (Wq @ vals) @ eqs.C.T - eqs.rhs
    ok7, r2, r1 = spurious_free(sp, Xq)
    out = {"rule": os.path.basename(rule_path), "space": os.path.basename(space_path), "points": len(Wq),
           "C6_min_weight_x_n": float(Wq.min() * len(Wq)), "C6_min_bary": float(Xq.min()),
           "C8_degree": Dc, "C8_rank": len(rows), "C8_full": len(rows) == nparts,
           "C8_max_residual": float(np.abs(res).max()), "C7": ok7, "C7_sigma": [r2, r1]}
    print(json.dumps(out))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        verify(*sys.argv[2:5])
    elif sys.argv[1] == "count":
        from fem_test import load_element
        e = load_element(sys.argv[2])[0]
        sp = FloatSpace(sys.argv[3])
        Dc, rows, s, nparts = c8_rows(sp, e["degree"])
        print(f"{os.path.basename(sys.argv[3])}: D {sp.D}, C8 degree {Dc}, rank {len(rows)} of {nparts} "
              f"(full degree-{Dc} rule); singular values around the cut: "
              + " ".join(f"{x:.1e}" for x in s[max(len(rows) - 3, 0):len(rows) + 3]))

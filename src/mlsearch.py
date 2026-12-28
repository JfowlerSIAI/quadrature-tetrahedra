"""Search for symmetric mass-lumped simplex elements.

For a space U (P_p plus extra monomial orbits, or Mulder's U(p0..pd)):
  1. count nodes per sub-simplex from the trace dimensions,
  2. enumerate symmetric node patterns whose permutation character equals
     the character of U (necessary for unisolvence),
  3. for each pattern with #unknowns >= #equations, run Levenberg-Marquardt from
     random starts on the invariant exactness equations,
  4. accept solutions with positive weights, valid distinct nodes, and a
     nonsingular generalized Vandermonde.
"""

import argparse
import json
import sys
import time
from itertools import permutations, product
import numpy as np

try:
    from mlfast import FastProblem  # numba-compiled LM; optional
except ImportError:
    FastProblem = None
USE_FAST = True  # set False to force the pure-Python LM path

from mlcore import (Space, face_space, invariant_equations, EquationSystem, orbit_types,
                    orbit_character, conjugacy_reps, generic_params, generators_from_spec)


def parse_partitions(s):
    if not s:
        return []
    return [tuple(int(c) for c in part.split(".")) for part in s.split(",")]


def build_space(d, p=None, pm=None, extras=()):
    if pm is not None:
        return Space(d, pm=pm)
    return Space(d, gens=generators_from_spec(d, p, extras))


def trace_counts(space):
    """Interior node count required on a vertex/edge/face/cell for a conforming element."""
    d = space.d
    dims = [None] * (d + 1)
    s = space
    chain = [space]
    while s.d > 1:
        s = face_space(s)
        chain.append(s)
    # chain[k] has dimension d-k ; dims of sub-simplex spaces
    sub_dims = {s.d: s.dim for s in chain}
    sub_dims[0] = 1
    # interior counts: n_k = dim_k - sum_{j<k} C(k+1, j+1) * n_j
    from math import comb
    n = {}
    for k in range(0, d + 1):
        n[k] = sub_dims[k] - sum(comb(k + 1, j + 1) * n[j] for j in range(k))
    return n


def facet_orbit_character(ot, perm, rng=None):
    """Points of a generic orbit on the facet x_d = 0 fixed by perm (a permutation of 0..d-1)."""
    rng = np.random.default_rng(12345) if rng is None else rng
    pts = ot.points(generic_params(ot, rng))
    full = list(perm) + [len(perm)]
    return sum(1 for p in pts if abs(p[-1]) < 1e-12 and np.allclose(p[full], p))


def enumerate_patterns(space, counts, max_patterns=10**6):
    d = space.d
    ots = orbit_types(d)
    by_face = {k: [o for o in ots if o.dim_face == k] for k in range(d + 1)}
    # per-subsimplex contribution: size of the orbit divided by the number of such sub-simplices
    from math import comb
    nsub = {k: comb(d + 1, k + 1) for k in range(d + 1)}

    def splits(k, target):
        """All multisets of orbit types of dimension k whose per-subsimplex count sums to target."""
        types = by_face[k]
        per = [o.size // nsub[k] for o in types]
        res = []

        def rec(i, remaining, cur):
            if i == len(types):
                if remaining == 0:
                    res.append(tuple(cur))
                return
            o = types[i]
            maxc = remaining // per[i]
            if o.nparams == 0:
                maxc = min(maxc, 1)
            for c in range(maxc + 1):
                rec(i + 1, remaining - c * per[i], cur + [(o.name, c)] if c else cur)

        if target < 0:
            return []
        rec(0, target, [])
        return res

    choices = [splits(k, counts[k]) for k in range(d + 1)]
    reps = conjugacy_reps(d)
    chi_U = {k: space.character(v) for k, v in reps.items()}
    ot_by_name = {o.name: o for o in ots}
    chi_o = {o.name: {k: orbit_character(o, v) for k, v in reps.items()} for o in ots}
    # Per-block condition (Mulder 2023, Thm 1): the Vandermonde is block triangular by
    # sub-simplex, so each block must match on its own. Face orbits share stabilizers with
    # interior orbits (F3~I4, F~I12, F6~I24), so the whole-element character alone lets a
    # pattern trade a face orbit for an interior one. Also match the S_d character of the
    # facet trace space against the nodes lying on the facet x_d = 0.
    chi_Ff, chi_of = None, None
    if d >= 3:
        reps_f = conjugacy_reps(d - 1)
        chi_Ff = {k: face_space(space).character(v) for k, v in reps_f.items()}
        chi_of = {o.name: {k: facet_orbit_character(o, v) for k, v in reps_f.items()}
                  for o in ots if o.dim_face < d}
    pats = []
    rejected = 0
    for combo in product(*choices):
        pat = [item for part in combo for item in part]
        chi = {k: sum(c * chi_o[name][k] for name, c in pat) for k in reps}
        if chi != chi_U:
            rejected += 1
            continue
        if chi_Ff is not None:
            chf = {k: sum(c * chi_of[name][k] for name, c in pat if name in chi_of) for k in chi_Ff}
            if chf != chi_Ff:
                rejected += 1
                continue
        pats.append(pat)
        if len(pats) >= max_patterns:
            break
    return pats, rejected, chi_U, ot_by_name


class Problem:
    def __init__(self, eqs, orbits):
        self.eqs = eqs
        self.orbits = orbits  # list of OrbitType (one per orbit instance)
        self.np = sum(o.nparams for o in orbits)
        self.nw = len(orbits)
        self.nunk = self.np + self.nw
        self.neq = eqs.C.shape[0]

    def split(self, z):
        ts, i = [], 0
        for o in self.orbits:
            ts.append(z[i:i + o.nparams])
            i += o.nparams
        return ts, z[self.np:]

    def residual_jac(self, z):
        ts, w = self.split(z)
        reps = np.array([o.rep(t) for o, t in zip(self.orbits, ts)])
        mv, mg = self.eqs.msym(reps)
        sizes = np.array([o.size for o in self.orbits], dtype=float)
        M = (w * sizes) @ mv
        R = self.eqs.C @ M - self.eqs.rhs
        J = np.zeros((self.neq, self.nunk))
        col = 0
        for k, (o, t) in enumerate(zip(self.orbits, ts)):
            if o.nparams:
                dm = mg[k] @ o.A  # (nparts, nparams)
                J[:, col:col + o.nparams] = self.eqs.C @ (w[k] * o.size * dm)
                col += o.nparams
        J[:, self.np:] = self.eqs.C @ (mv * sizes[:, None]).T
        return R, J

    def constraint_terms(self, z, delta):
        """Penalty residuals relu(delta - g) for positivity of weights and of the
        nonzero barycentric coordinates of each orbit representative, plus Jacobian."""
        ts, w = self.split(z)
        n_nodes = sum(o.size for o in self.orbits)
        rows, jac = [], []
        col = 0
        for o, t in zip(self.orbits, ts):
            rep = o.rep(t)
            for i in range(o.d + 1):
                if o.nparams and (np.any(o.A[i] != 0)):
                    g = rep[i]
                    v = delta - g
                    jr = np.zeros(self.nunk)
                    if v > 0:
                        jr[col:col + o.nparams] = -o.A[i]
                    rows.append(max(v, 0.0))
                    jac.append(jr)
            col += o.nparams
        for k in range(self.nw):
            v = delta / n_nodes - w[k]
            jr = np.zeros(self.nunk)
            if v > 0:
                jr[self.np + k] = -1.0
            rows.append(max(v, 0.0) * n_nodes)
            jac.append(jr * n_nodes)
        return np.array(rows), np.array(jac)

    def random_start(self, rng):
        z = []
        for o in self.orbits:
            z.extend(generic_params(o, rng))
        n_nodes = sum(o.size for o in self.orbits)
        w = rng.uniform(0.3, 1.7, self.nw) / n_nodes
        return np.concatenate([np.array(z), w])

    def valid(self, z):
        """Validity of the element, whichever equivalent orbit parameters z uses (see canonicalize)."""
        ts, w = self.split(canonicalize(self, z))
        if np.any(w <= 0):
            return False, "weight"
        for o, t in zip(self.orbits, ts):
            if not o.check(t):
                return False, "position"
        pts = self.nodes(z)
        dmin = min_pair_dist(pts)
        if dmin < 1e-6:
            return False, "coincident"
        return True, ""

    def nodes(self, z):
        ts, w = self.split(z)
        P, W = [], []
        for o, t, wk in zip(self.orbits, ts, w):
            pts = o.points(t)
            P.append(pts)
            W.extend([wk] * len(pts))
        return np.vstack(P) if len(P) > 1 else P[0], np.array(W)


def canonicalize(prob, z):
    """Map each orbit's parameters to the canonical region of its type without changing the node set.
    The equations only see the node set, so a solver can end at an equivalent parametrization that
    OrbitType.check rejects. Of the current types only E has one: t > 1/2 is the same nodes as 1 - t.
    For each orbit failing its check, try the parameters of every permuted representative and keep one
    that passes. An orbit with no such representative (a node outside the element) is left unchanged."""
    z = np.array(z, dtype=float)
    col = 0
    for o in prob.orbits:
        k = o.nparams
        t = z[col:col + k]
        if k and not o.check(t):
            r = o.rep(t)
            for perm in set(permutations(range(o.d + 1))):
                t2 = np.linalg.lstsq(o.A, r[list(perm)] - o.b, rcond=None)[0]
                if np.abs(o.A @ t2 + o.b - r[list(perm)]).max() < 1e-12 and o.check(t2):
                    z[col:col + k] = t2
                    break
        col += k
    return z


def min_pair_dist(ptsw):
    pts = ptsw[0] if isinstance(ptsw, tuple) else ptsw
    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.sqrt((diff ** 2).sum(-1))
    np.fill_diagonal(dist, np.inf)
    return dist.min()


class VarPro:
    """Variable projection: weights eliminated by linear least squares.

    Unknowns are the node parameters only. Residual = (I - A A^+) rhs with
    A[:, k] = C m(rep_k) |orbit_k|; Jacobian by the Kaufman approximation."""

    def __init__(self, prob):
        self.prob = prob

    def _A(self, t_all):
        p = self.prob
        ts, _ = p.split(np.concatenate([t_all, np.zeros(p.nw)]))
        reps = np.array([o.rep(t) for o, t in zip(p.orbits, ts)])
        mv, mg = p.eqs.msym(reps)
        sizes = np.array([o.size for o in p.orbits], dtype=float)
        A = p.eqs.C @ (mv * sizes[:, None]).T
        return A, mg, ts, sizes

    def weights(self, t_all):
        A, _, _, _ = self._A(t_all)
        return np.linalg.lstsq(A, self.prob.eqs.rhs, rcond=None)[0]

    def residual_jac(self, t_all):
        p = self.prob
        A, mg, ts, sizes = self._A(t_all)
        Q, Rr = np.linalg.qr(A)
        w = np.linalg.lstsq(A, p.eqs.rhs, rcond=None)[0]
        res = A @ w - p.eqs.rhs
        J = np.zeros((p.neq, p.np))
        col = 0
        for k, o in enumerate(p.orbits):
            if o.nparams:
                dA = p.eqs.C @ (mg[k] @ o.A) * sizes[k]  # (neq, nparams): d column_k / dt
                v = dA * w[k]
                J[:, col:col + o.nparams] = v - Q @ (Q.T @ v)
                col += o.nparams
        return res, J


def full_from_varpro(prob, t_all):
    vp = VarPro(prob)
    return np.concatenate([t_all, vp.weights(t_all)])


class Penalized:
    """Residual = exactness equations stacked with positivity penalties."""

    def __init__(self, prob, delta, mu=1.0):
        self.prob, self.delta, self.mu = prob, delta, mu

    def residual_jac(self, z):
        R, J = self.prob.residual_jac(z)
        Rp, Jp = self.prob.constraint_terms(z, self.delta)
        return np.concatenate([R, self.mu * Rp]), np.vstack([J, self.mu * Jp])


def lm(prob, z, iters=300, tol=1e-28):
    lam = 1e-3
    R, J = prob.residual_jac(z)
    f = R @ R
    for it in range(iters):
        if f < tol:
            break
        A = J.T @ J
        g = J.T @ R
        diag = np.diag(A).copy()
        diag[diag == 0] = 1.0
        improved = False
        for _ in range(12):
            try:
                step = np.linalg.solve(A + lam * np.diag(diag), -g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            zn = z + step
            Rn, Jn = prob.residual_jac(zn)
            fn = Rn @ Rn
            if np.isfinite(fn) and fn < f:
                z, R, J, f = zn, Rn, Jn, fn
                lam = max(lam / 3, 1e-12)
                improved = True
                break
            lam *= 4
        if not improved:
            break
    return z, f


def unisolvence(space, nodes):
    V = space.eval_basis(nodes)
    if V.shape[0] != V.shape[1]:
        return 0.0
    s = np.linalg.svd(V, compute_uv=False)
    return s[-1] / s[0]


POLISH_GATE = 1e-12  # skip the full polish when the VarPro residual^2 is above this


def search_pattern(space, eqs, pat, ot_by_name, starts, rng, iters=300, penalty_delta=0.0):
    orbits = []
    for name, c in pat:
        orbits.extend([ot_by_name[name]] * c)
    prob = Problem(eqs, orbits)
    fast = FastProblem(prob) if FastProblem is not None and USE_FAST else None
    sols = []
    best = np.inf
    reasons = {}
    for s in range(starts):
        z0 = prob.random_start(rng)
        # variable projection over node parameters, then a full polish
        if fast is not None:
            t, fvp = fast.lm_varpro(z0[:prob.np], iters)
        else:
            t, fvp = lm(VarPro(prob), z0[:prob.np], iters=iters)
        if fvp > POLISH_GATE:
            # VarPro stalled at a local minimum, which is also one of the full problem:
            # the polish cannot reach an exact solution from here, so skip it
            best = min(best, fvp)
            continue
        if fast is not None:
            z, f = fast.lm_full(np.concatenate([t, fast.varpro_weights(t)]), 100)
        else:
            z, f = lm(prob, full_from_varpro(prob, t), iters=100)
        if penalty_delta > 0 and prob.nunk > prob.neq and f < 1e-24:
            # move along the solution family towards strict feasibility
            ok, _ = prob.valid(z)
            if not ok:
                z2, _ = lm(Penalized(prob, penalty_delta), z, iters=800)
                z3, f3 = lm(prob, z2, iters=100)
                if f3 < 1e-24:
                    z, f = z3, f3
        best = min(best, f)
        if f > 1e-24:
            continue
        z = canonicalize(prob, z)  # so that dedupe sees one parametrization per element
        ok, why = prob.valid(z)
        if not ok:
            reasons[why] = reasons.get(why, 0) + 1
            continue
        nodes, W = prob.nodes(z)
        u = unisolvence(space, nodes)
        if u < 1e-13:
            reasons["unisolvence"] = reasons.get("unisolvence", 0) + 1
            continue
        ts, w = prob.split(z)
        sols.append({"residual2": float(f), "min_weight": float(w.min()), "unisolvence": float(u),
                     "params": [list(map(float, t)) for t in ts], "weights": list(map(float, w)),
                     "start": s})
    search_pattern.last_reasons = reasons
    return prob, sols, best


def dedupe(sols, tol=1e-7):
    out = []
    for s in sols:
        key = np.concatenate([np.concatenate([np.array(t) for t in s["params"]]) if s["params"] else [],
                              s["weights"]])
        if not any(np.allclose(key, k, atol=tol) for k, _ in out):
            out.append((key, s))
    return [s for _, s in out]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d", type=int, default=3)
    ap.add_argument("--p", type=int, help="element degree (P_p is always included)")
    ap.add_argument("--pm", type=str, help="Mulder U(p0,...,pd), e.g. 3,3,4,5")
    ap.add_argument("--extras", type=str, default="",
                    help="extra monomial orbits as partitions, e.g. 3.1.1,4.1.1.1")
    ap.add_argument("--criterion", choices=["new", "old"], default="new")
    ap.add_argument("--starts", type=int, default=50)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-patterns", type=int, default=100000)
    ap.add_argument("--only-count", action="store_true")
    ap.add_argument("--penalty", type=float, default=0.0,
                    help="if > 0, also run penalized LM keeping weights/coordinates above this margin")
    ap.add_argument("--out", type=str)
    a = ap.parse_args()

    if a.pm:
        pm = tuple(int(x) for x in a.pm.split(","))
        space = build_space(a.d, pm=pm)
        p = pm[0]
    else:
        space = build_space(a.d, p=a.p, extras=parse_partitions(a.extras))
        p = a.p
    counts = trace_counts(space)
    D, rows = invariant_equations(space, p - 2, a.criterion)
    eqs = EquationSystem(space.d, D, rows)
    pats, rejected, chi, ot_by_name = enumerate_patterns(space, counts, a.max_patterns)
    head = {"d": a.d, "p": p, "pm": a.pm, "extras": a.extras, "criterion": a.criterion,
            "dim": space.dim, "counts": counts, "equations": len(rows), "character": {str(k): v for k, v in chi.items()},
            "patterns": len(pats), "patterns_rejected_by_character": rejected, "seed": a.seed,
            "starts": a.starts, "command": " ".join(sys.argv)}
    print(json.dumps(head))
    if a.only_count:
        for pat in pats:
            orbits = [ot_by_name[n] for n, c in pat for _ in range(c)]
            nunk = sum(o.nparams for o in orbits) + len(orbits)
            print(json.dumps({"pattern": pat, "unknowns": nunk, "equations": len(rows)}))
        return
    rng = np.random.default_rng(a.seed)
    outf = open(a.out, "a") if a.out else None
    if outf:
        outf.write(json.dumps({"header": head}) + "\n")
    for pat in pats:
        orbits = [ot_by_name[n] for n, c in pat for _ in range(c)]
        nunk = sum(o.nparams for o in orbits) + len(orbits)
        if nunk < len(rows):
            rec = {"pattern": pat, "unknowns": nunk, "equations": len(rows), "skipped": "underdetermined"}
            print(json.dumps(rec))
            if outf:
                outf.write(json.dumps(rec) + "\n")
            continue
        t0 = time.time()
        prob, sols, best = search_pattern(space, eqs, pat, ot_by_name, a.starts, rng, a.iters,
                                          penalty_delta=a.penalty)
        sols = dedupe(sols)
        rec = {"pattern": pat, "unknowns": nunk, "equations": len(rows), "best_residual2": best,
               "n_solutions": len(sols), "seconds": round(time.time() - t0, 2),
               "rejected": search_pattern.last_reasons, "solutions": sols}
        summary = {k: v for k, v in rec.items() if k != "solutions"}
        if sols:
            summary["best_min_weight"] = max(s["min_weight"] for s in sols)
        print(json.dumps(summary), flush=True)
        if outf:
            outf.write(json.dumps(rec) + "\n")
            outf.flush()


if __name__ == "__main__":
    main()

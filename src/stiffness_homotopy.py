"""Homotopy search for symmetric stiffness rules (F27): no seed, no basin.

F21 found that the degree-15/16 C8 systems cannot be searched by random or locally seeded
Levenberg-Marquardt starts: the basin of each rule is about 0.003 wide. Path tracking does not
need a basin. For a square configuration (params = equations) let F(z) = C M(z) be the C8 moment
map and b* its right-hand side. Draw a random real interior start z0 (positive weights), so z0
solves F(z) = b0 := F(z0), and track z along the parameter path

    b0  ->  bm = (b0 + b*)/2 + i*gamma*|b* - b0|*v  ->  b*

(two straight segments, v a random unit vector) in complex arithmetic. With gamma > 0 the path
avoids the real folds where the real Newton homotopy of F21 died, with probability one. Every
path that does not diverge ends at a complex solution of F(z) = b*; the real ones are candidate
rules and are polished and checked exactly as in stiffness_search.py (positive, interior,
distinct, spurious-free). Small gamma keeps paths near the real continuation and raises the
fraction of real endpoints; gamma -> 0 is the failed real homotopy.

Configurations with params > equations get (params - equations) random real affine slices
through z0 (fixed along the path), which picks a random real section of the solution family.

  python src/stiffness_homotopy.py ML4n72 --only 0.3.1.3.0 --paths 200 --out results/stiffness/hom/x.json
  python src/stiffness_homotopy.py ML6n298 --only 1.4.2.11.2 --paths 2000 --gammas 0.02,0.1 --out ...
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlcore import EquationSystem, orbit_types, generic_params
from mlsearch import Problem, lm
import stiffness_rule as sr
from stiffness_search import (equations, CACHE, configurations, INTERIOR, SIZE, NPAR, spurious_free,
                              dedupe)


class CSystem:
    """Batched complex evaluation of the C8 moment map of one configuration.

    Unknowns z = (orbit params..., u_1..u_norb) with weights w_k = u_k / npts (so u ~ 1)."""

    def __init__(self, eqs, orbits, nslice=0, rng=None, Crhs=None):
        self.eqs = eqs
        self.C, rhs = Crhs if Crhs is not None else (eqs.C, eqs.rhs)
        self.rhs = rhs.astype(complex)
        self.orbits = orbits
        self.A = [o.A for o in orbits]
        self.b = [o.b for o in orbits]
        self.sizes = np.array([o.size for o in orbits], dtype=float)
        self.npts = int(self.sizes.sum())
        self.wscale = 1.0 / self.npts
        self.np = sum(o.nparams for o in orbits)
        self.nw = len(orbits)
        self.nunk = self.np + self.nw
        self.neq0 = self.C.shape[0]
        self.nslice = nslice
        self.L = None
        if nslice:
            L = (rng or np.random.default_rng()).standard_normal((nslice, self.nunk))
            self.L = L / np.linalg.norm(L, axis=1, keepdims=True)
        self.neq = self.neq0 + nslice
        self.E = eqs._E
        self.Em1 = eqs._Em1
        self.maxe = eqs._maxe
        self.S = eqs._S
        self.cols = np.arange(4)

    def msym(self, x):
        n = 4
        P = np.empty((x.shape[0], n, self.maxe + 1), dtype=x.dtype)
        P[:, :, 0] = 1.0
        for k in range(1, self.maxe + 1):
            P[:, :, k] = P[:, :, k - 1] * x
        F = P[:, self.cols, self.E]
        G = self.E * P[:, self.cols, self.Em1]
        pre = np.ones_like(F)
        suf = np.ones_like(F)
        for i in range(1, n):
            pre[:, :, i] = pre[:, :, i - 1] * F[:, :, i - 1]
        for i in range(n - 2, -1, -1):
            suf[:, :, i] = suf[:, :, i + 1] * F[:, :, i + 1]
        vals = pre[:, :, -1] * F[:, :, -1]
        grads = (G * pre * suf).transpose(0, 2, 1)
        return vals @ self.S, (grads @ self.S).transpose(0, 2, 1)

    def eval(self, Z):
        """Z (P, nunk) -> F (P, neq), J (P, neq, nunk)."""
        P = Z.shape[0]
        no = self.nw
        reps = np.empty((P, no, 4), dtype=Z.dtype)
        col = 0
        for k in range(no):
            npk = self.A[k].shape[1]
            reps[:, k, :] = Z[:, col:col + npk] @ self.A[k].T + self.b[k]
            col += npk
        mv, mg = self.msym(reps.reshape(-1, 4))
        nparts = mv.shape[1]
        mv = mv.reshape(P, no, nparts)
        mg = mg.reshape(P, no, nparts, 4)
        coef = Z[:, self.np:] * self.wscale * self.sizes  # (P, no)
        M = np.einsum("pk,pkn->pn", coef, mv)
        Fv = np.empty((P, self.neq), dtype=Z.dtype)
        Fv[:, :self.neq0] = M @ self.C.T
        J = np.zeros((P, self.neq, self.nunk), dtype=Z.dtype)
        col = 0
        for k in range(no):
            npk = self.A[k].shape[1]
            if npk:
                dm = (mg[:, k] @ self.A[k]) * coef[:, k, None, None]  # (P, nparts, npk)
                J[:, :self.neq0, col:col + npk] = np.einsum("en,pnj->pej", self.C, dm)
                col += npk
        J[:, :self.neq0, self.np:] = np.einsum("en,pkn->pek", self.C,
                                               mv * (self.sizes * self.wscale)[None, :, None])
        if self.nslice:
            Fv[:, self.neq0:] = Z @ self.L.T
            J[:, self.neq0:, :] = self.L
        return Fv, J

    def random_start(self, rng):
        z = []
        for o in self.orbits:
            z.extend(generic_params(o, rng))
        u = rng.uniform(0.3, 1.7, self.nw)
        return np.concatenate([np.array(z), u])

    def to_problem_z(self, z):
        return np.concatenate([z[:self.np], z[self.np:] * self.wscale])


def _solve(J, r):
    try:
        return np.linalg.solve(J, r[..., None])[..., 0], np.zeros(len(J), bool)
    except np.linalg.LinAlgError:
        out = np.zeros_like(r)
        bad = np.zeros(len(J), bool)
        for i in range(len(J)):
            try:
                out[i] = np.linalg.solve(J[i], r[i])
            except np.linalg.LinAlgError:
                bad[i] = True
        return out, bad


def track(sys_, Z, ba, bb, h0=0.02, hmax=0.1, hmin=1e-9, max_steps=4000, endgame=False):
    """Track F(z) = ba + s (bb - ba) from s = 0 to 1 for every row of Z.
    Returns (Z, status) with status 0 = reached, 1 = step underflow, 2 = diverged, 3 = singular,
    4 = too many steps."""
    P = len(Z)
    Z = Z.astype(complex).copy()
    ba = np.broadcast_to(ba, (P, sys_.neq)).astype(complex)
    db = np.broadcast_to(bb, (P, sys_.neq)).astype(complex) - ba
    s = np.zeros(P)
    h = np.full(P, h0)
    status = np.full(P, -1)
    steps = np.zeros(P, int)
    while True:
        act = np.where(status < 0)[0]
        if len(act) == 0:
            break
        z = Z[act]
        d = db[act]
        hh = np.minimum(h[act], 1.0 - s[act])[:, None]

        def vel(zz):
            _, J = sys_.eval(zz)
            v, bad = _solve(J, d)
            return v, bad
        k1, b1 = vel(z)
        k2, b2 = vel(z + hh / 2 * k1)
        k3, b3 = vel(z + hh / 2 * k2)
        k4, b4 = vel(z + hh * k3)
        zp = z + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        bad = b1 | b2 | b3 | b4
        st = s[act] + hh[:, 0]
        bt = ba[act] + st[:, None] * d
        scale = 1.0 + np.linalg.norm(zp, axis=1)
        dz0 = None
        for it in range(3):
            Fv, J = sys_.eval(zp)
            dz, b5 = _solve(J, Fv - bt)
            bad |= b5
            zp = zp - dz
            nd = np.linalg.norm(dz, axis=1) / scale
            if dz0 is None:
                dz0 = nd
        # Newton must converge, but near the mirror loci of an orbit parametrization the Jacobian
        # condition reaches 1e9 and the attainable accuracy is ~cond*eps: accept a stalled last step
        # once it is well below the first correction
        ok = (~bad) & np.isfinite(nd) & (dz0 < 1e-4) & ((nd < 1e-10) | ((nd < 1e-6) & (nd < 1e-2 * dz0)))
        for j, i in enumerate(act):
            steps[i] += 1
            if ok[j]:
                Z[i] = zp[j]
                s[i] = st[j]
                h[i] = min(hmax, h[i] * 2.0)
                if s[i] >= 1.0 - 1e-14:
                    status[i] = 0
                elif np.linalg.norm(Z[i]) > 1e6:
                    status[i] = 2
            else:
                h[i] *= 0.5
                if h[i] < hmin:
                    status[i] = 3 if bad[j] else 1
            if status[i] < 0 and steps[i] > max_steps:
                status[i] = 4
    return Z, status


def refine(sys_, Z, b, iters=8):
    for _ in range(iters):
        Fv, J = sys_.eval(Z)
        dz, _ = _solve(J, Fv - b)
        Z = Z - dz
    Fv, J = sys_.eval(Z)
    return Z, np.linalg.norm(Fv - b, axis=1), np.linalg.cond(J)


def orthonormal_transform(eqs, rows):
    """C8 equations in an L2(simplex)-orthonormal basis of their own span.

    G = C_raw Gm C_raw^T (exact rationals) = L D L^T, T = D^(-1/2) L^(-1); returns (T C_raw, T rhs_raw)
    in eqs.parts order. In the monomial basis the Jacobian condition at random starts is 1e7-1e10;
    the tracker solves the same equations after this transform."""
    from fractions import Fraction as Fr
    from mlcore import simplex_integral, distinct_perms, n_distinct_perms
    parts = eqs.parts
    pidx = {lam: i for i, lam in enumerate(parts)}
    n, m = len(parts), len(rows)
    Gm = [[Fr(0)] * n for _ in range(n)]
    for i, lam in enumerate(parts):
        nl = n_distinct_perms(lam)
        for j in range(i, n):
            Gm[i][j] = Gm[j][i] = nl * sum(simplex_integral(tuple(a + b for a, b in zip(lam, f)), 3)
                                           for f in distinct_perms(parts[j]))
    Craw = [[Fr(0)] * n for _ in range(m)]
    rraw = [Fr(0)] * m
    for j, r in enumerate(rows):
        for lam, c in r.items():
            Craw[j][pidx[lam]] = Fr(c)
            rraw[j] += c * n_distinct_perms(lam) * simplex_integral(lam, 3)
    CG = [[sum(Craw[a][k] * Gm[k][l] for k in range(n) if Craw[a][k]) for l in range(n)] for a in range(m)]
    G = [[sum(CG[a][l] * Craw[b][l] for l in range(n) if Craw[b][l]) for b in range(m)] for a in range(m)]
    # LDL^T, then X = L^-1 [C_raw | rhs_raw] by forward substitution
    L = [[Fr(0)] * m for _ in range(m)]
    D = [Fr(0)] * m
    for i in range(m):
        for j in range(i):
            L[i][j] = (G[i][j] - sum(L[i][k] * L[j][k] * D[k] for k in range(j))) / D[j]
        L[i][i] = Fr(1)
        D[i] = G[i][i] - sum(L[i][k] ** 2 * D[k] for k in range(i))
    X = [Craw[i][:] + [rraw[i]] for i in range(m)]
    for i in range(m):
        for k in range(i):
            if L[i][k]:
                X[i] = [x - L[i][k] * y for x, y in zip(X[i], X[k])]
    out = np.array([[float(x) for x in row] for row in X]) / np.sqrt(np.array([float(d) for d in D]))[:, None]
    return out[:, :n], out[:, n]


_G = {}


def seed_config(path):
    """(K, z) of a fully symmetric rule JSON in this tool's unknowns (weights scaled by npts)."""
    from stiffness_verify import load_rule
    from stiffness_tables import orbit_decomposition
    _, X, W = load_rule(path)
    orb = sorted(orbit_decomposition(X, W), key=lambda o: INTERIOR.index(o[0]))
    K = tuple(sum(1 for o in orb if o[0] == n) for n in INTERIOR)
    t = [v for o in orb for v in o[1]]
    return K, np.array(t + [o[2] * len(X) for o in orb], dtype=float)


def _init(element, space_file, seed_rule=""):
    if space_file:
        from stiffness_space import FloatSpace, equations as space_equations
        from fem_test import load_element
        space = FloatSpace(space_file)
        D, rows = space_equations(space, load_element(element)[0]["degree"])
    else:
        D, rows = equations(element)
        space = sr.element_space(element)[1]
    _G["eqs"] = EquationSystem(3, D, rows)
    _G["ot"] = {o.name: o for o in orbit_types(3)}
    _G["space"] = space
    if seed_rule:
        _G["seed_K"], _G["seed_z"] = seed_config(seed_rule)
    import hashlib, pickle
    key = hashlib.sha1(repr(sorted((tuple(sorted(r.items())) for r in rows))).encode()).hexdigest()[:10]
    f = os.path.join(CACHE, f"orthoT_{key}.pkl")
    if os.path.exists(f):
        _G["Crhs"] = pickle.load(open(f, "rb"))
    else:
        _G["Crhs"] = orthonormal_transform(_G["eqs"], rows)
        os.makedirs(CACHE, exist_ok=True)
        pickle.dump(_G["Crhs"], open(f, "wb"))


def _run(task):
    """One batch of paths in configuration K. Returns per-path endpoint records."""
    K, seed, npaths, gamma, sigma = task
    rng = np.random.default_rng(seed)
    orbits = [_G["ot"][n] for k, n in zip(K, INTERIOR) for _ in range(k)]
    eqs = _G["eqs"]
    npar = sum(o.nparams for o in orbits) + len(orbits)
    nslice = npar - eqs.C.shape[0]
    t0 = time.time()
    out = []
    # slices differ per path: build one system per path when nslice > 0
    systems = [CSystem(eqs, orbits, nslice, rng, _G["Crhs"]) for _ in range(npaths if nslice else 1)]
    if sigma is None:
        Z0 = np.array([systems[0].random_start(rng) for _ in range(npaths)])
    else:  # seeded: the seed rule's z with every orbit parameter perturbed by N(0, sigma^2)
        Z0 = []
        for _ in range(npaths):
            z = _G["seed_z"].copy()
            col = 0
            for o in orbits:
                for _ in range(100):
                    q = z[col:col + o.nparams] + sigma * rng.standard_normal(o.nparams)
                    if o.check(q):
                        break
                z[col:col + o.nparams] = q
                col += o.nparams
            Z0.append(z)
        Z0 = np.array(Z0)
    if nslice:
        F0 = np.array([s_.eval(Z0[i:i + 1])[0][0] for i, s_ in enumerate(systems)])
        groups = [[i] for i in range(npaths)]
    else:
        F0 = systems[0].eval(Z0)[0]
        groups = [list(range(npaths))]
    for g in groups:
        sy = systems[g[0]] if nslice else systems[0]
        b0 = F0[g]
        bstar = np.concatenate([sy.rhs, F0[g[0], sy.neq0:]]) if nslice else sy.rhs
        bstar = np.broadcast_to(bstar, b0.shape)
        v = rng.standard_normal(b0.shape) + 0j
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        bm = (b0 + bstar) / 2 + 1j * gamma * np.linalg.norm(bstar - b0, axis=1, keepdims=True) * v
        Z1, st1 = track(sy, Z0[g], b0, bm)
        Z2, st2 = track(sy, Z1, bm, bstar)
        st = np.where(st1 != 0, 10 + st1, st2)
        Zr, res, cond = refine(sy, Z2, bstar)
        for j, i in enumerate(g):
            rec = {"status": int(st[j]), "res": float(res[j]), "cond": float(cond[j]),
                   "imag": float(np.max(np.abs(Zr[j].imag))) if st[j] == 0 else None}
            if st[j] == 0 and res[j] < 1e-9 and rec["imag"] < 1e-6:
                rec.update(check_real(sy, orbits, Zr[j].real, K))
            out.append(rec)
    return K, seed, (gamma, sigma), out, time.time() - t0


def check_real(sy, orbits, z, K):
    """Polish a real endpoint with LM on the full C8 system and test C6/C7."""
    prob = Problem(_G["eqs"], orbits)
    zz = sy.to_problem_z(z)
    zz, f = lm(prob, zz, iters=50)
    ok, why = prob.valid(zz)
    rec = {"real": True, "residual2": float(f), "valid": bool(ok and f < 1e-24), "why": why}
    if ok and f < 1e-24:
        X, _ = prob.nodes(zz)
        c7, r2, r1 = spurious_free(_G["space"], X)
        rec["c7"] = bool(c7)
        rec["valid"] = bool(c7)
        if not c7:
            rec["why"] = "spurious"
    ts, w = prob.split(zz)
    rec.update({"K": list(K), "params": [list(map(float, t)) for t in ts],
                "weights": list(map(float, w))})
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("element")
    ap.add_argument("--space", default="")
    ap.add_argument("--only", default="", help="comma list of configurations a.b.c.d.e")
    ap.add_argument("--min-points", type=int, default=1)
    ap.add_argument("--max-points", type=int, default=0)
    ap.add_argument("--extra", type=int, default=0, help="params up to neq + extra (sliced)")
    ap.add_argument("--paths", type=int, default=200, help="paths per configuration and gamma")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--gammas", default="0.05")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed-rule", default="", help="start from this rule, perturbed (its configuration)")
    ap.add_argument("--sigmas", default="0.01", help="with --seed-rule: position perturbations")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    _init(a.element, a.space, a.seed_rule)
    neq = _G["eqs"].C.shape[0]
    if a.seed_rule:
        cfgs = [_G["seed_K"]]
    elif a.only:
        cfgs = [tuple(int(x) for x in s.split(".")) for s in a.only.split(",")]
    else:
        cfgs = [K for _, _, K in configurations(neq, a.min_points, a.max_points, a.extra)]
    gammas = [float(g) for g in a.gammas.split(",")]
    sigmas = [float(x) for x in a.sigmas.split(",")] if a.seed_rule else [None]
    tasks = []
    for ci, K in enumerate(cfgs):
        for gi, (g, sg) in enumerate([(g, sg) for g in gammas for sg in sigmas]):
            for b in range(0, a.paths, a.batch):
                tasks.append((K, a.seed * 10**7 + ci * 10**5 + gi * 10**4 + b,
                              min(a.batch, a.paths - b), g, sg))
    print(f"{a.element}: {neq} equations, {len(cfgs)} configurations, {len(tasks)} batches", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    summary = {}
    rules = []
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.element, a.space, a.seed_rule)) as pool:
        for K, seed, g, recs, dt in pool.imap_unordered(_run, tasks):
            key = f"{'.'.join(map(str, K))}|{g}"
            s = summary.setdefault(key, {"paths": 0, "reached": 0, "real": 0, "valid": 0,
                                         "why": {}, "status": {}, "time": 0.0})
            s["time"] += dt
            for r in recs:
                s["paths"] += 1
                s["status"][str(r["status"])] = s["status"].get(str(r["status"]), 0) + 1
                if r["status"] == 0:
                    s["reached"] += 1
                if r.get("real"):
                    s["real"] += 1
                    if r["valid"]:
                        s["valid"] += 1
                        rules.append(r)
                    else:
                        s["why"][r["why"]] = s["why"].get(r["why"], 0) + 1
            print(f"[{time.time() - t0:7.0f}s] {key}: {s['paths']} paths, reached {s['reached']}, "
                  f"real {s['real']}, valid {s['valid']} {s['why']}", flush=True)
    uniq = dedupe(rules)
    for r in uniq:
        npts = sum(k * SIZE[n] for k, n in zip(r["K"], INTERIOR))
        print(f"rule {npts} pts K={r['K']} res2={r['residual2']:.1e} wmin={min(r['weights']):.3e}")
    json.dump({"element": a.element, "neq": neq, "summary": summary, "rules": uniq,
               "time": time.time() - t0, "args": vars(a)}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

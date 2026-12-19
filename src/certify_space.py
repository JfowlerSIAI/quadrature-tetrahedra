"""Rigorous certificate for an element whose space comes from spaceopt.py (F25/F26 face-move spaces), F29.

The element's nodes and weights are already proven (certify.py: a Krawczyk box of radius r around the hiprec point,
frozen columns exact). The optimized space is given only as float rows U_f. This proves that there is a space U*
within a computed distance of U_f such that (nodes, weights, U*) is a valid mass-lumped element:

  (a) P_p in U*;  (b) U* is S4-invariant;  (c) the rule is exact on U* x P_{p-2};  (d) dim U* = n and the nodes are
  unisolvent;  (e) the trace of U* on a face has dimension = number of face nodes and is unisolvent on them.

Construction (as spaceopt.Setup, but with exact rational structure). U* = P_p + sum over lift slots o of the 24
images of v_o + f_o + sum over irrep slots s of the 24 images of h_s, with
  * v_o the canonical lift (a generator monomial of the own space U0, homogenized: integer coefficients),
  * f_o in R_o = (bubbles b*P_kmax + face functions on the lift's support)^{H_o}, H_o the stabilizer of v_o
    (rational basis, exact rref),
  * h_s in R_s = the bubbles in the isotypic component of irrep r that are fixed by the subgroup K_r (rational),
  * the lift coefficients x = (x_o) in an exact rational subspace N of the relations: for every left null vector a
    of B = [P_p; g.v_o] (exact, flint), sum a_(o,g) g.f_o = 0, and the same for the face-trace rows of B.
Then (a), (b) hold by construction. Structural upper bounds (exact): the relations give rank[P_p; g.(v_o+f_o)] <=
rank B = r0 and face-trace rank <= the own space's; a K_r-fixed vector of an r-isotypic module generates at most
dim r dimensions (Ind_K^G triv contains r once, dim r^K = 1). So dim U* <= r0 + sum need_r dim r = n.

(c): P_p and v_o are in U0, exact by the node certificate (U0 x P_{p-2} exact <=> its invariant equations hold).
The images of an exact H-invariant f are exact (the rule is S4-invariant), and E(f q) = E(f avg_H q). So the
conditions are G(X*) z = 0 with rows E_{X*}(f_o q), q in (P_{p-2})^{H_o}, and E_{X*}(h_s q), q in the r-isotypic,
K_r-fixed part of P_{p-2}. G is an arb ball matrix over the node box. With the float solution z_f (Setup's
parameters re-expressed in these bases), z* = z_f - G^T (G G^T)^{-1} G z_f is enclosed by arb for every point of
the box (G full row rank is certified by the solve). For the true nodes, z* solves G z = 0 exactly.

(d), (e): n generator rows (chosen by pivoted QR on the floats) have a nonsingular nodal matrix (arb solve), so
dim U* >= n, hence = n, and the nodes are unisolvent. The same for the face trace at the face nodes.

usage (from src/): certify_space.py SPACE.json [--hiprec H.json --cert C.json] [--prec 256] --out CERT.json
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import time
from fractions import Fraction
import numpy as np
import flint
from flint import fmpz_mat, fmpq_mat, fmpq, arb, arb_mat

from mlcore import monomials, simplex_integral, orbit_types
from spaceopt import Setup, homog_vec, G, IRREPS, IRREP_DIM, IRREP_CHAR, IRREP_SUBGROUP, cycle_type


# ---------------------------------------------------------------- exact helpers

def int_rows(A):
    A = np.asarray(A)
    R = np.rint(A)
    assert np.abs(A - R).max() == 0, "expected integer coefficients"
    return R.astype(np.int64)


def fz(A):
    A = int_rows(A)
    return fmpz_mat(A.shape[0], A.shape[1], [int(v) for v in A.ravel()])


def row_basis(M):
    """Exact rational row basis (rref nonzero rows) of an fmpz/fmpq matrix -> fmpq_mat (r x ncols)."""
    Q = fmpq_mat(M)
    R, rank = Q.rref()
    return fmpq_mat(rank, Q.ncols(), [R[i, j] for i in range(rank) for j in range(Q.ncols())])


def left_null(M):
    """Exact basis (rows, fmpz) of {a : a M = 0}."""
    N, nul = M.transpose().nullspace()
    return fmpz_mat(nul, N.nrows(), [N[i, j] for j in range(nul) for i in range(N.nrows())])


def nullspace_q(M):
    """Exact null space of an fmpq_mat from its rref: (fmpq_mat ncols x k, k)."""
    R, rank = M.rref()
    nc = M.ncols()
    piv, r = [], 0
    for j in range(nc):
        if r < rank and R[r, j] != 0:
            piv.append(j)
            r += 1
    free = [j for j in range(nc) if j not in set(piv)]
    cols = []
    for f in free:
        v = [fmpq(0)] * nc
        v[f] = fmpq(1)
        for i, pj in enumerate(piv):
            v[pj] = -R[i, f]
        cols.append(v)
    return fmpq_mat([[cols[k][i] for k in range(len(free))] for i in range(nc)]), len(free)


def to_np(M):
    return np.array([[float(M[i, j]) for j in range(M.ncols())] for i in range(M.nrows())])


def arbm(M):
    """fmpq_mat or float ndarray -> arb_mat (floats taken as exact)."""
    if isinstance(M, np.ndarray):
        return arb_mat(M.shape[0], M.shape[1], [arb(float(v)) for v in M.ravel()])
    return arb_mat(M.nrows(), M.ncols(), [arb(M[i, j]) for i in range(M.nrows()) for j in range(M.ncols())])


def rad_max(M):
    return max(float(M[i, j].rad()) for i in range(M.nrows()) for j in range(M.ncols()))


def nonsingular(A):
    """True if every matrix in the ball matrix A is nonsingular (arb solve against I succeeds)."""
    n = A.nrows()
    try:
        X = A.solve(arb_mat(n, n, [arb(int(i == j)) for i in range(n) for j in range(n)]))
    except ZeroDivisionError:
        return False, np.inf
    return True, rad_max(X)


# ---------------------------------------------------------------- node box

def node_box(hp_path, cert_path, element):
    hp = json.load(open(hp_path))
    hpat = hp["pattern"] if isinstance(hp["pattern"], list) else json.loads(hp["pattern"].replace("'", '"'))
    assert [list(x) for x in hpat] == [list(x) for x in element["pattern"]], "hiprec pattern differs from the element's"
    cert = json.load(open(cert_path))
    assert cert["krawczyk_inside"] and cert["coordinates_positive"], "element certificate does not hold"
    r = Fraction(cert["radius"])
    frozen = set(cert["frozen_columns"])
    ot = {o.name: o for o in orbit_types(3)}
    pattern = element["pattern"]
    orbits = [ot[n] for n, k in pattern for _ in range(k)]
    fr = lambda v: Fraction(v).limit_denominator(1000)
    params = [[Fraction(v) for v in t] for t in hp["params"]]
    weights = [Fraction(v) for v in hp["weights_per_node"]]
    nP = sum(len(t) for t in params)
    ball = lambda q, free: arb(fmpq(q.numerator, q.denominator), fmpq(r.numerator, r.denominator) if free else 0)
    col = 0
    X, W, Xm = [], [], []
    for k, (o, t) in enumerate(zip(orbits, params)):
        tv = []
        for v in t:
            tv.append(ball(v, col not in frozen))
            col += 1
        wk = ball(weights[k], (nP + k) not in frozen)
        rep = []
        for c in range(4):
            acc = arb(fmpq(fr(o.b[c]).numerator, fr(o.b[c]).denominator))
            for j in range(o.nparams):
                a = fr(o.A[c, j])
                if a:
                    acc += tv[j] * fmpq(a.numerator, a.denominator)
            rep.append(acc)
        mid = [float(x.mid()) for x in rep]
        seen = set()
        from itertools import permutations
        for g in permutations(range(4)):
            key = tuple(round(mid[i], 12) for i in g)
            if key in seen:
                continue
            seen.add(key)
            X.append([rep[i] for i in g])
            Xm.append([mid[i] for i in g])
            W.append(wk)
    return X, W, np.array(Xm)


def mono_values(X, mons):
    """arb_mat (nodes x len(mons)) of x^m."""
    maxe = max(max(m) for m in mons)
    rows = []
    for x in X:
        pw = [[arb(1)] for _ in range(4)]
        for c in range(4):
            for e in range(1, maxe + 1):
                pw[c].append(pw[c][-1] * x[c])
        rows.append([pw[0][m[0]] * pw[1][m[1]] * pw[2][m[2]] * pw[3][m[3]] for m in mons])
    return arb_mat(len(rows), len(mons), [v for row in rows for v in row])


# ---------------------------------------------------------------- C7 (F31)

def c7_certificate(a, gens_a, Gf, pick, mons, n, t0):
    """C7 for (U*, rule): u in U* with grad u = 0 at every rule point is constant.

    The rule points are enclosed by certify_rule (Krawczyk), the n picked generators are a basis of U* (nodal matrix
    nonsingular over the box). In barycentric coordinates the tangential derivatives of a homogeneous f are
    D_i f = d_i f - d_0 f (i = 1, 2, 3), an invertible linear image of the Cartesian gradient. Constants are in U*
    (P_p is), so the gradient matrix G (3 n_q x n) has rank <= n - 1. An (n-1) x (n-1) minor of G that is nonsingular
    over every box gives rank = n - 1: the only u with grad u = 0 at the points are constants. With positive weights
    (also from the rule certificate), the quadrature stiffness G^T diag(w) G has nullity exactly 1.
    """
    from certify_rule import certified_points
    from scipy.linalg import qr
    ok_rule, pts, wts = certified_points(a.rule, a.rule_degree)
    print(f"C7: rule {os.path.basename(a.rule)} certified (Krawczyk, positive, interior): {ok_rule}, "
          f"{len(pts)} points [{time.time() - t0:.0f}s]", flush=True)
    maxe = max(max(m) for m in mons)
    rows = []
    for x in pts:
        pw = [[arb(1)] for _ in range(4)]
        for c in range(4):
            for e in range(1, maxe + 1):
                pw[c].append(pw[c][-1] * x[c])

        def dmono(m, c):
            if m[c] == 0:
                return arb(0)
            e = list(m)
            e[c] -= 1
            return m[c] * pw[0][e[0]] * pw[1][e[1]] * pw[2][e[2]] * pw[3][e[3]]
        for i in (1, 2, 3):
            rows.append([dmono(m, i) - dmono(m, 0) for m in mons])
    DM = arb_mat(len(rows), len(mons), [v for r in rows for v in r])
    Rows = arb_mat(len(mons), n, [gens_a[j][k] for k in range(len(mons)) for j in pick])
    Ga = DM * Rows
    Gm = np.array([[float(Ga[i, j].mid()) for j in range(n)] for i in range(Ga.nrows())])
    sv = np.linalg.svd(Gm, compute_uv=False)
    _, _, Vt = np.linalg.svd(Gm)
    null = Vt[-1]
    drop = int(np.argmax(np.abs(null)))  # dropping the column with the largest null-vector entry keeps rank n-1
    cols = [j for j in range(n) if j != drop]
    Gc = Gm[:, cols] / np.linalg.norm(Gm[:, cols], axis=0)
    _, _, piv = qr(Gc.T, pivoting=True, mode="economic")
    rsel = sorted(int(i) for i in piv[:n - 1])
    sub = arb_mat(n - 1, n - 1, [Ga[i, j] * arb(1.0 / np.linalg.norm(Gm[:, j])) for i in rsel for j in cols])
    subm = np.array([[float(sub[i, j].mid()) for j in range(n - 1)] for i in range(n - 1)])
    ok_minor, rinv = nonsingular(sub)
    radG = rad_max(Ga)
    print(f"C7: gradient matrix {Ga.nrows()} x {n} (max radius {radG:.1e}); float singular values {sv[0]:.2e} .. "
          f"{sv[-2]:.2e}, {sv[-1]:.1e}; minor cond {np.linalg.cond(subm):.2e}; nonsingular over the boxes: {ok_minor} "
          f"(inverse radius {rinv:.1e}) [{time.time() - t0:.0f}s]", flush=True)
    wmin = min(wts, key=lambda v: float(v.mid()))
    proven = bool(ok_rule and ok_minor)
    print(f"C7 PROVEN (nullity of the quadrature stiffness = 1): {proven}", flush=True)
    return {"rule": a.rule, "rule_degree": a.rule_degree, "rule_certified": ok_rule, "points": len(pts),
            "min_weight_lb": float(wmin.mid() - wmin.rad()), "gradient_rows": Ga.nrows(),
            "max_radius_G": radG, "singular_values": [float(sv[0]), float(sv[-2]), float(sv[-1])],
            "dropped_column": drop, "minor_cond": float(np.linalg.cond(subm)), "minor_nonsingular": ok_minor,
            "minor_inverse_radius": rinv, "proven": proven}


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("space")
    ap.add_argument("--hiprec", default="")
    ap.add_argument("--cert", default="")
    ap.add_argument("--prec", type=int, default=256)
    ap.add_argument("--rho", type=int, default=4, help="random relation combinations for the null-space candidate")
    ap.add_argument("--rule", default="", help="stiffness rule with a square orbit system: also prove C7 (F31)")
    ap.add_argument("--rule-degree", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    flint.ctx.prec = a.prec
    t0 = time.time()
    sp = json.load(open(a.space))
    epath = sp["element"]
    el = json.load(open(epath))
    hpath = a.hiprec or epath.replace(".json", "-hiprec.json")
    cpath = a.cert or epath.replace(".json", "-certificate.json")
    face = True  # every F24-F26 space is a face-move space
    st = Setup(epath, sp["kmax"], os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "scratch"),
               face_moves=face)
    p, D, mons, n = st.p, st.D, st.mons, st.n
    nm = len(mons)
    col = st.col
    Uf = np.array(sp["space_rows_homog_D"])
    y = np.array(sp["params"])
    Us = st.space_rows(y)
    sv = np.linalg.svd(np.vstack([Us, Uf]), compute_uv=False)
    span_ok = int((sv > 1e-9 * sv[0]).sum()) == n
    print(f"{os.path.basename(a.space)}: element {el['name']}, p {p}, D {D}, n {n}; params reproduce the rows: {span_ok}",
          flush=True)
    assert span_ok, "Setup params do not reproduce the space rows (BLAS thread count?)"
    perm = []  # (P_g v)[i] = v[perm[g][i]]
    for P in st.Ps:
        perm.append(np.argmax(P, axis=1))
    log = {"space": a.space, "element": epath, "hiprec": hpath, "element_certificate": cpath, "prec": a.prec}

    # ---- exact structure
    P5 = int_rows(st.P5)
    lifts = [(key, int_rows(v), H) for key, v, H in st.lifts]
    imgs = [np.array([v[perm[G.index(g)]] for g in G]) for _, v, _ in lifts]
    B = np.vstack([P5] + imgs)
    Bz = fz(B)
    r0 = Bz.rank()
    rel = left_null(Bz)
    fidx = np.array([i for i, m in enumerate(mons) if m[3] == 0])
    Bf = fz(B[:, fidx])
    rkf = Bf.rank()
    relf = left_null(Bf)
    need = st.need
    n_bound = r0 + sum(need[r] * IRREP_DIM[r] for r in IRREPS)
    nface = int((np.abs(st.X[:, 3]) == 0).sum())
    print(f"exact: rank B = {r0}, {rel.nrows()} relations; face trace rank {rkf} ({relf.nrows()} relations); "
          f"dim bound {n_bound} (n = {n}); face nodes {nface}", flush=True)
    assert n_bound == n and rkf == nface

    kmax = sp["kmax"]
    bub = sorted({tuple(1 + v for v in beta) for d in range(kmax + 1) for beta in monomials(d, 4)})
    pool = np.array([homog_vec(b, D, col) for b in bub])

    def sumP(Hs, coef=None):
        S = np.zeros((nm, nm))
        for g in Hs:
            S += (1 if coef is None else coef(g)) * st.Ps[G.index(g)]
        return S

    raw = []
    for kind, name, v, A, off in st.slots:
        if kind == "lift":
            key = name
            H = [h for k, _, h in st.lifts if k == key][0]
            vv = [vv for k, vv, _ in st.lifts if k == key][0]
            # support of the lift generator: the original generator exponent is the key's pattern placed as in v;
            # recover it from Setup's lift_reps through the H-invariant monomial with the fewest total degree
            gen = [m for m, c in zip(mons, vv) if c]
            supp = sorted({i for m in gen for i in range(4) if m[i] > 0 and all(mm[i] > 0 for mm in gen)})
            faces = [supp] if len(supp) == 3 else [sorted(supp + [t]) for t in range(4) if t not in supp]
            facef = []
            for Sf in faces:
                for dd in range(0, D - 3 + 1):
                    for m in monomials(dd, 3):
                        e = [0, 0, 0, 0]
                        for idx, i in enumerate(Sf):
                            e[i] = 1 + m[idx]
                        facef.append(homog_vec(tuple(e), D, col))
            P2 = np.vstack([pool, np.array(facef)])
            M = int_rows(P2) @ int_rows(sumP(H)).T
            R = row_basis(fz(M))
            raw.append(("lift", key, R, H, None))
        else:
            r = name.split("#")[0]
            K = list(IRREP_SUBGROUP[r]())
            Pr = sumP(G, lambda g: IRREP_CHAR[r][cycle_type(g)])
            RK = sumP(K)
            M = int_rows(pool) @ int_rows(Pr).T @ int_rows(RK).T
            R = row_basis(fz(M))
            raw.append(("irrep", name, R, K, r))
    dims = [R.nrows() for _, _, R, _, _ in raw]
    print("raw slot dims", [(nm_, d) for (_, nm_, _, _, _), d in zip(raw, dims)], f"[{time.time() - t0:.0f}s]", flush=True)
    # float coefficients of Setup's corrections in the raw bases
    c = st.expand(y)
    xf = []
    worst = 0.0
    for (kind, name, v, A, off), (_, _, R, _, _) in zip(st.slots, raw):
        f = c[off:off + A.shape[0]] @ A if A.shape[0] else np.zeros(nm)
        Rn = to_np(R)
        x, *_ = np.linalg.lstsq(Rn.T, f, rcond=None)
        worst = max(worst, np.abs(Rn.T @ x - f).max() / max(np.abs(f).max(), 1e-300))
        xf.append(x)
    print(f"Setup corrections in the raw bases: max rel residual {worst:.1e}", flush=True)
    assert worst < 1e-9
    li = [i for i, s in enumerate(raw) if s[0] == "lift"]
    ii = [i for i, s in enumerate(raw) if s[0] == "irrep"]

    # ---- relation null space (exact): candidate from random combinations, then verified against every relation
    rng = np.random.default_rng(12345)
    offs = np.cumsum([0] + [dims[i] for i in li])
    nx = int(offs[-1])
    relz = [(rel, None), (relf, fidx)]

    RT = {i: fmpq_mat(raw[i][2].transpose()) for i in li}

    def A_of(alpha, t):
        """sum_g alpha[(o,g)] P_g as an fmpz_mat (nm x nm); (P_g v)[k] = v[perm[g][k]]."""
        A = [[0] * nm for _ in range(nm)]
        for gi in range(24):
            coef = int(alpha[P5.shape[0] + 24 * t + gi])
            if coef:
                pk = perm[gi]
                for k in range(nm):
                    A[k][int(pk[k])] += coef
        return fmpz_mat(A)

    def blocks_for(alpha, idx):
        """exact rows (nm or len(idx)) x nx: sum_o A_o(alpha) R_o^T, restricted to idx."""
        parts = [A_of(alpha, t) * RT[i] for t, i in enumerate(li)]
        kk = range(nm) if idx is None else [int(k) for k in idx]
        return fmpq_mat([[parts[t][k, j] for t in range(len(li)) for j in range(dims[li[t]])] for k in kk])

    stack = []
    for relm, idx in relz:
        for _ in range(a.rho):
            rho = rng.integers(-3, 4, relm.nrows())
            alpha = [sum(int(rho[q]) * relm[q, j] for q in range(relm.nrows()) if rho[q]) for j in range(relm.ncols())]
            stack.append(blocks_for(alpha, idx))
    Mst = fmpq_mat([[m[i, j] for j in range(nx)] for m in stack for i in range(m.nrows())])
    print(f"stacked relation sample {Mst.nrows()} x {nx} [{time.time() - t0:.0f}s]", flush=True)
    N, nz = nullspace_q(Mst)
    print(f"relation null space candidate: {nz} of {nx} (Setup: {st.Nlift.shape[1]}) [{time.time() - t0:.0f}s]", flush=True)
    # exact verification: for every relation a and every null vector, sum a_(o,g) g.f_o = 0
    ok_rel = True
    for relm, idx in relz:
        for t, i in enumerate(li):
            pass
        # images of all null vectors at once: F[(o,g), k, col]
        tot = None
        for t, i in enumerate(li):
            R = raw[i][2]
            Nt = fmpq_mat(dims[i], nz, [N[int(offs[t]) + r_, j] for r_ in range(dims[i]) for j in range(nz)])
            Fo = R.transpose() * Nt  # nm x nz: f_o for every null vector
            sub = fmpq_mat(relm.nrows(), 24, [relm[q, P5.shape[0] + 24 * t + gi] for q in range(relm.nrows())
                                                 for gi in range(24)])
            kk = range(nm) if idx is None else [int(k) for k in idx]
            for gi in range(24):
                pk = perm[gi]
                img = fmpq_mat(len(kk), nz, [Fo[int(pk[k]), j] for k in kk for j in range(nz)])
                colv = fmpq_mat(relm.nrows(), 1, [sub[q, gi] for q in range(relm.nrows())])
                term = colv * fmpq_mat(1, len(kk) * nz, [img[r_, j] for r_ in range(len(kk)) for j in range(nz)])
                tot = term if tot is None else tot + term
        nzero = sum(1 for q in range(tot.nrows()) for j in range(tot.ncols()) if tot[q, j] != 0)
        ok_rel &= nzero == 0
    print(f"every relation holds exactly on the null space: {ok_rel} [{time.time() - t0:.0f}s]", flush=True)
    assert ok_rel
    Nf = to_np(N)
    xL = np.concatenate([xf[i] for i in li])
    zL, *_ = np.linalg.lstsq(Nf, xL, rcond=None)
    print(f"float lift corrections in the null space: residual {np.abs(Nf @ zL - xL).max() / np.abs(xL).max():.1e}",
          flush=True)

    # ---- exactness at the true nodes. E(f q) = sum_lam e_lam (coefficient of m_lam in avg_G(f q)), with the
    # moment errors e_lam = E(m_lam) of degree Dt = D + p - 2. The node certificate gives E = 0 exactly on
    # Z = Sym(U0 x P_{p-2}) (homogenized), so e = Psi eps with Psi an exact basis of Z's annihilator.
    X, W, Xm = node_box(hpath, cpath, el)
    Dt = D + p - 2
    Lm = list(monomials(Dt, 4))
    cL = {m: i for i, m in enumerate(Lm)}
    parts = sorted({tuple(sorted(m, reverse=True)) for m in Lm})
    pidx = {lam: i for i, lam in enumerate(parts)}
    lam_of = [pidx[tuple(sorted(m, reverse=True))] for m in Lm]
    Np = [lam_of.count(k) for k in range(len(parts))]
    L = len(parts)
    VL = mono_values(X, Lm)
    mom = arb_mat(1, len(W), W) * VL
    ints = [simplex_integral(m, 3) for m in Lm]
    e = [arb(0)] * L
    for j, m in enumerate(Lm):
        e[lam_of[j]] += mom[0, j] - arb(fmpq(ints[j].numerator, ints[j].denominator))
    print(f"moment errors e_lam (degree {Dt}, {L} partitions): max |mid| {max(abs(float(v.mid())) for v in e):.1e}, "
          f"max radius {max(float(v.rad()) for v in e):.1e} [{time.time() - t0:.0f}s]", flush=True)

    def to_lam(vec):
        """coefficient vector over Lm -> rational vector over partitions (coefficient of E(m_lam))."""
        out = [fmpq(0)] * L
        for j, c_ in enumerate(vec):
            if c_:
                out[lam_of[j]] += fmpq(int(c_), Np[lam_of[j]])
        return out

    from fem_test import load_element
    _, sp0, _, _ = load_element(epath)
    # P_p and the canonical lifts must lie in the own space U0 (then they are exact by the node certificate)
    U0z = fz(np.array([homog_vec(tuple(b_), D, col) for b_ in sp0.basis]))
    r_u0 = U0z.rank()
    ext = fz(np.vstack([np.array([homog_vec(tuple(b_), D, col) for b_ in sp0.basis]), P5] + [v[None] for _, v, _ in lifts]))
    in_u0 = ext.rank() == r_u0 == n
    print(f"P_p and canonical lifts in the own space U0 (dim {r_u0}): {in_u0}", flush=True)
    assert in_u0
    log["P_p_and_lifts_in_U0"] = in_u0
    zrows = [to_lam(homog_vec(tuple(x_ + y_ for x_, y_ in zip(b_, q)), Dt, cL))
             for b_ in sp0.basis for q in monomials(p - 2, 4)]
    Zm = row_basis(fmpq_mat(zrows))
    Psi, K = nullspace_q(Zm)
    Ze = arbm(Zm) * arb_mat(L, 1, e)
    PsiA = arbm(Psi)
    eps = (PsiA.transpose() * PsiA).solve(PsiA.transpose() * arb_mat(L, 1, e))
    res = arb_mat(L, 1, e) - PsiA * eps
    print(f"exact on Z (rank {Zm.nrows()} of {L}): max |Z e| {max(abs(float(Ze[i, 0].mid())) + float(Ze[i, 0].rad()) for i in range(Ze.nrows())):.1e}; "
          f"{K} free moment errors eps, |e - Psi eps| {max(abs(float(res[i, 0].mid())) + float(res[i, 0].rad()) for i in range(L)):.1e}",
          flush=True)
    qmons = list(monomials(p - 2, 4))
    from spaceopt import perm_matrices
    Psq = perm_matrices(qmons, {m: i for i, m in enumerate(qmons)})

    def qsub(Hs, r=None):
        """Rational basis (rows over qmons) of {S_H Pr q}: the H-fixed (and r-isotypic) part of P_{p-2}."""
        S = sum(Psq[G.index(g)] for g in Hs)
        if r is not None:
            S = S @ sum(IRREP_CHAR[r][cycle_type(g)] * Psq[gi] for gi, g in enumerate(G))
        return row_basis(fz(S.T))

    def mq_lam(qv):
        """fmpq_mat (nm x L): f -> partition coefficients of f q, for q = sum qv[t] x^qmons[t]."""
        M = [[fmpq(0)] * L for _ in range(nm)]
        for t, c_ in enumerate(qv):
            if c_ == 0:
                continue
            for k, m in enumerate(mons):
                lj = lam_of[cL[tuple(x_ + y_ for x_, y_ in zip(m, qmons[t]))]]
                M[k][lj] += c_ / Np[lj]
        return fmpq_mat(M)

    def slot_rows(i, Nblock=None):
        """[C_r] (cols x K, exact) for the slot's exactness rows; row functional = (C_r eps)^T coords."""
        kind, name, R, Hs, r = raw[i]
        Qb = qsub(Hs, r)
        out = []
        for j in range(Qb.nrows()):
            Ar = R * mq_lam([Qb[j, t] for t in range(len(qmons))])  # dim x L
            Cr = Ar * Psi                                             # dim x K
            out.append(Cr if Nblock is None else Nblock.transpose() * Cr)
        return out

    def independent(Cs):
        """indices of rows that are rationally independent as functionals of (coords, eps) jointly."""
        if not Cs:
            return [], 0
        flat = fmpq_mat([[C[a_, b_] for a_ in range(C.nrows()) for b_ in range(C.ncols())] for C in Cs])
        Rt, rk = flat.transpose().rref()
        piv, rr = [], 0
        for j in range(Rt.ncols()):
            if rr < rk and Rt[rr, j] != 0:
                piv.append(j)
                rr += 1
        return piv, rk

    def ball_rows(Cs, idx):
        rows = []
        for r_ in idx:
            g = arbm(Cs[r_]) * eps
            rows.append([g[k, 0] for k in range(g.nrows())])
        return arb_mat(len(rows), len(rows[0]), [v for row in rows for v in row]) if rows else None

    def verified_solve(A, r):
        """Enclosure of A^-1 r for every A, r in the balls (Rump's residual bound with a float inverse R):
        y0 = R mid(r); E = I - R A; if ||E||_inf < 1 then |y - y0|_inf <= ||R (r - A y0)||_inf / (1 - ||E||_inf)."""
        m = A.nrows()
        Am = np.array([[float(A[i, j].mid()) for j in range(m)] for i in range(m)])
        Rf = np.linalg.inv(Am)
        Ra = arbm(Rf)
        rm = np.array([float(r[i, 0].mid()) for i in range(m)])
        y0 = arbm((Rf @ rm).reshape(-1, 1))
        I = arb_mat(m, m, [arb(int(i == j)) for i in range(m) for j in range(m)])
        E = I - Ra * A
        nE = max(sum(float(abs(E[i, j]).upper()) for j in range(m)) for i in range(m))
        if not nE < 1:
            raise SystemExit(f"verified solve failed: ||I - R A|| = {nE:.3g}")
        d = Ra * (r - A * y0)
        bound = max(float(abs(d[i, 0]).upper()) for i in range(m)) / (1 - nE)
        return arb_mat(m, 1, [arb(y0[i, 0].mid(), bound) for i in range(m)]), nE

    def project(Bm, zf, label):
        zf_a = arbm(zf.reshape(-1, 1))
        if Bm is None:
            return zf_a, 0.0
        yv, nE = verified_solve(Bm * Bm.transpose(), Bm * zf_a)
        z = zf_a - Bm.transpose() * yv
        shift = max(abs(float(z[k, 0].mid()) - zf[k]) + float(z[k, 0].rad()) for k in range(len(zf)))
        return z, shift

    Crows = []
    for t, i in enumerate(li):
        Nt = fmpq_mat([[N[int(offs[t]) + r_, j] for j in range(nz)] for r_ in range(dims[i])])
        Crows += slot_rows(i, Nt)
    idxL, rkL = independent(Crows)
    BL = ball_rows(Crows, idxL)
    BLm = np.array([[float(BL[i, j].mid()) for j in range(nz)] for i in range(BL.nrows())])
    s_ = np.linalg.svd(BLm, compute_uv=False)
    print(f"lift exactness rows: {len(Crows)}, structurally independent {rkL}; singular values {s_[0]:.2e} .. {s_[-1]:.2e}; "
          f"float residual {np.abs(BLm @ zL).max():.1e} [{time.time() - t0:.0f}s]", flush=True)
    zLs, shL = project(BL, zL, "lifts")
    print(f"lift correction certified: |z* - z_f| <= {shL:.2e} (|z_f| {np.abs(zL).max():.2e}) [{time.time() - t0:.0f}s]",
          flush=True)
    xL_a = arbm(N) * zLs
    funcs = {}  # slot index -> arb coefficients (nm) of v_o + f_o or h_s
    for t, i in enumerate(li):
        xo = arb_mat(dims[i], 1, [xL_a[int(offs[t]) + k, 0] for k in range(dims[i])])
        fo = arbm(raw[i][2].transpose()) * xo
        v = lifts[t][1]
        funcs[i] = [fo[k, 0] + int(v[k]) for k in range(nm)]
    shifts = {"lifts": shL}
    exact_rows = {"lifts": [len(Crows), rkL]}
    for i in ii:
        Cs = slot_rows(i)
        idx, rk = independent(Cs)
        zi, sh = project(ball_rows(Cs, idx), xf[i], raw[i][1])
        hi = arbm(raw[i][2].transpose()) * zi
        funcs[i] = [hi[k, 0] for k in range(nm)]
        shifts[raw[i][1]] = sh
        exact_rows[raw[i][1]] = [len(Cs), rk]
    log["exactness_rows_total_independent"] = exact_rows
    log["free_moment_errors"] = K
    print("irrep corrections certified: " + ", ".join(f"{k} {v:.1e}" for k, v in shifts.items() if k != "lifts"),
          flush=True)
    log["max_coefficient_shift"] = shifts

    # ---- unisolvence and face trace
    gens_f, gens_a = [], []
    for row in P5:
        gens_f.append(row.astype(float))
        gens_a.append([arb(int(v)) for v in row])
    for i in sorted(funcs):
        fv = funcs[i]
        fm = np.array([float(v.mid()) for v in fv])
        for gi in range(24):
            pk = perm[gi]
            gens_f.append(fm[pk])
            gens_a.append([fv[int(pk[k])] for k in range(nm)])
    Gf = np.array(gens_f)
    sv = np.linalg.svd(np.vstack([Gf, Uf]), compute_uv=False)
    same = int((sv > 1e-8 * sv[0]).sum()) == n
    print(f"certified generators span the float space: {same}", flush=True)
    # choose n generator rows: P_p first, then pivoted QR on the rest (normalized)
    from scipy.linalg import qr
    Xf = Xm
    MXf = np.prod(Xf[:, None, :] ** np.array(mons, float)[None], axis=2)
    Vg = MXf @ Gf.T  # nodes x gens
    Vn = Vg / np.linalg.norm(Vg, axis=0)
    _, _, piv = qr(Vn, pivoting=True, mode="economic")
    pick = list(piv[:n])
    print(f"float nodal matrix on the picked rows: cond {np.linalg.cond(Vg[:, pick]):.2e}", flush=True)
    MX = mono_values(X, mons)
    Rows = arb_mat(nm, n, [gens_a[j][k] for k in range(nm) for j in pick])
    scale = arb_mat(n, n, [arb(1.0 / np.linalg.norm(Vg[:, j])) if i == jj else arb(0)
                           for i, j in enumerate(pick) for jj in range(n)])
    Vn_a = MX * Rows * scale
    uni, rinv = nonsingular(Vn_a)
    print(f"nodal matrix nonsingular over the box: {uni} (inverse radius {rinv:.1e}) [{time.time() - t0:.0f}s]",
          flush=True)
    fn = [i for i in range(len(X)) if Xm[i, 3] == 0.0 and float(X[i][3].rad()) == 0]
    fidx_l = [int(k) for k in fidx]
    Tg = MXf[fn][:, fidx] @ Gf[:, fidx].T
    Tn = Tg / np.maximum(np.linalg.norm(Tg, axis=0), 1e-300)
    _, _, pivf = qr(Tn, pivoting=True, mode="economic")
    pickf = list(pivf[:len(fn)])
    MXface = arb_mat(len(fn), len(fidx_l), [MX[i, k] for i in fn for k in fidx_l])
    RowsF = arb_mat(len(fidx_l), len(fn), [gens_a[j][k] for k in fidx_l for j in pickf])
    scaleF = arb_mat(len(fn), len(fn), [arb(1.0 / np.linalg.norm(Tg[:, j])) if i == jj else arb(0)
                                        for i, j in enumerate(pickf) for jj in range(len(fn))])
    fok, rf = nonsingular(MXface * RowsF * scaleF)
    print(f"face trace at the {len(fn)} face nodes nonsingular over the box: {fok} (inverse radius {rf:.1e})", flush=True)
    proven = bool(span_ok and same and uni and fok and ok_rel)  # the space; C7 is reported separately
    if a.rule:
        log["c7"] = c7_certificate(a, gens_a, Gf, pick, mons, n, t0)
    log.update({"n": n, "p": p, "D": D, "rank_B": r0, "relations": rel.nrows(), "face_relations": relf.nrows(),
                "dim_upper_bound": n_bound, "face_trace_upper_bound": rkf, "face_nodes": len(fn),
                "raw_slot_dims": dims, "null_space_dim": nz, "relations_verified_exactly": ok_rel,
                "certified_span_matches_float_rows": same,
                "unisolvent": uni, "face_unisolvent": fok, "proven": proven,
                "seconds": round(time.time() - t0, 1)})
    print(f"PROVEN: {proven}  [{time.time() - t0:.0f}s]", flush=True)
    json.dump(log, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

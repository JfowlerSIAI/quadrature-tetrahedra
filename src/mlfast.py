"""Numba-compiled Levenberg-Marquardt for mlsearch.

Compiles the two solves that run for every random start: LM on the
variable-projection residual (node parameters only), then the LM polish of the
full residual (node parameters and weights). The arithmetic is the same as
mlsearch.VarPro / Problem.residual_jac / lm. Only the order of floating-point
operations differs, so trajectories match the Python path only approximately.

Import fails cleanly when numba is not installed; mlsearch then uses the
Python path.
"""

import numpy as np
from numba import njit

MODE_VARPRO = 0
MODE_FULL = 1


@njit(cache=True)
def _columns(t, E, Em1, maxe, CS, OA, Ob, sizes, npar, off):
    """A[:, k] = |orbit_k| C m(rep_k) and dA_k = d A[:, k] / d t_k.

    Returns (A (neq, nw), dA (nw, neq, 3), ok). ok is False if anything overflowed."""
    nw = OA.shape[0]
    n = E.shape[1]
    nt = E.shape[0]
    neq = CS.shape[1]
    A = np.zeros((neq, nw))
    dA = np.zeros((nw, neq, 3))
    P = np.empty((n, maxe + 1))
    rep = np.empty(n)
    f = np.empty(n)
    pref = np.empty(n)
    # row k*(n+1) holds m-term values at rep_k, rows k*(n+1)+1+i their d/dx_i;
    # one matmul with CS then gives every column of A and of dA/drep
    VG = np.empty((nw * (n + 1), nt))
    for k in range(nw):
        for i in range(n):
            s = Ob[k, i]
            for j in range(npar[k]):
                s += OA[k, i, j] * t[off[k] + j]
            rep[i] = s
            P[i, 0] = 1.0
            for e in range(1, maxe + 1):
                P[i, e] = P[i, e - 1] * s
        r0 = k * (n + 1)
        for m in range(nt):
            # pre[i] = prod_{i2 < i} x_i2^e_i2, then sweep back with the suffix product
            pre = 1.0
            for i in range(n):
                f[i] = P[i, E[m, i]]
                pref[i] = pre
                pre *= f[i]
            VG[r0, m] = pre
            suf = 1.0
            for i in range(n - 1, -1, -1):
                VG[r0 + 1 + i, m] = E[m, i] * P[i, Em1[m, i]] * pref[i] * suf
                suf *= f[i]
    Y = VG @ CS  # (nw*(n+1), neq)
    for k in range(nw):
        r0 = k * (n + 1)
        sz = sizes[k]
        for q in range(neq):
            A[q, k] = sz * Y[r0, q]
            for j in range(npar[k]):
                a = 0.0
                for i in range(n):
                    a += Y[r0 + 1 + i, q] * OA[k, i, j]
                dA[k, q, j] = sz * a
    ok = True
    for v in Y.flat:
        if not np.isfinite(v):
            ok = False
            break
    return A, dA, ok


@njit(cache=True)
def _residual_jac(mode, z, E, Em1, maxe, CS, rhs, OA, Ob, sizes, npar, off, npt):
    """mode 0: VarPro residual (I - A A^+) rhs, Kaufman Jacobian, unknowns = node params.
    mode 1: full residual A w - rhs, unknowns = node params then weights."""
    nw = OA.shape[0]
    neq = CS.shape[1]
    nunk = npt if mode == MODE_VARPRO else npt + nw
    J = np.zeros((neq, nunk))
    A, dA, ok = _columns(z, E, Em1, maxe, CS, OA, Ob, sizes, npar, off)
    if not ok:
        return np.full(neq, np.inf), J, False
    if mode == MODE_VARPRO:
        rcond = np.finfo(np.float64).eps * max(neq, nw)
        w = np.linalg.lstsq(A, rhs, rcond)[0]
        Q, _ = np.linalg.qr(A)
    else:
        w = z[npt:]
    res = A @ w - rhs
    for k in range(nw):
        for j in range(npar[k]):
            for q in range(neq):
                J[q, off[k] + j] = dA[k, q, j] * w[k]
    if mode == MODE_VARPRO:
        # Kaufman: project the node-parameter columns onto range(A)^perp
        Qc = np.ascontiguousarray(Q)
        J = J - Qc @ (Qc.T @ J)
    else:
        J[:, npt:] = A
    return res, J, True


@njit(cache=True)
def lm(mode, z, iters, tol, E, Em1, maxe, CS, rhs, OA, Ob, sizes, npar, off, npt):
    """Same algorithm as mlsearch.lm. Returns (z, f)."""
    lam = 1e-3
    R, J, ok = _residual_jac(mode, z, E, Em1, maxe, CS, rhs, OA, Ob, sizes, npar, off, npt)
    f = R @ R if ok else np.inf
    if not ok:
        return z, f
    nunk = z.shape[0]
    for it in range(iters):
        if f < tol:
            break
        Am = J.T @ J
        g = J.T @ R
        diag = np.empty(nunk)
        for i in range(nunk):
            diag[i] = Am[i, i] if Am[i, i] != 0.0 else 1.0
        improved = False
        for _ in range(12):
            M = Am.copy()
            for i in range(nunk):
                M[i, i] += lam * diag[i]
            try:
                step = np.linalg.solve(M, -g)
            except Exception:
                lam *= 10
                continue
            zn = z + step
            Rn, Jn, okn = _residual_jac(mode, zn, E, Em1, maxe, CS, rhs, OA, Ob, sizes, npar, off, npt)
            fn = Rn @ Rn if okn else np.inf
            if np.isfinite(fn) and fn < f:
                z, R, J, f = zn, Rn, Jn, fn
                lam = max(lam / 3, 1e-12)
                improved = True
                break
            lam *= 4
        if not improved:
            break
    return z, f


class FastProblem:
    """Packs a mlsearch.Problem into arrays for the compiled kernels."""

    def __init__(self, prob):
        eqs = prob.eqs
        self.E = eqs._E.astype(np.int64)
        self.Em1 = eqs._Em1.astype(np.int64)
        self.maxe = eqs._maxe
        self.CS = np.ascontiguousarray(eqs._S @ eqs.C.T)  # (nterms, neq)
        self.rhs = eqs.rhs.copy()
        nw, n = len(prob.orbits), eqs.d + 1
        self.OA = np.zeros((nw, n, 3))
        self.Ob = np.zeros((nw, n))
        self.sizes = np.array([o.size for o in prob.orbits], dtype=float)
        self.npar = np.array([o.nparams for o in prob.orbits], dtype=np.int64)
        self.off = np.zeros(nw, dtype=np.int64)
        col = 0
        for k, o in enumerate(prob.orbits):
            self.OA[k, :, :o.nparams] = o.A
            self.Ob[k] = o.b
            self.off[k] = col
            col += o.nparams
        self.npt = prob.np

    def _args(self):
        return (self.E, self.Em1, self.maxe, self.CS, self.rhs, self.OA, self.Ob,
                self.sizes, self.npar, self.off, self.npt)

    def lm_varpro(self, t, iters, tol=1e-28):
        return lm(MODE_VARPRO, np.asarray(t, dtype=float).copy(), iters, tol, *self._args())

    def lm_full(self, z, iters, tol=1e-28):
        return lm(MODE_FULL, np.asarray(z, dtype=float).copy(), iters, tol, *self._args())

    def varpro_weights(self, t):
        A, _, _ = _columns(np.asarray(t, dtype=float), self.E, self.Em1, self.maxe, self.CS,
                           self.OA, self.Ob, self.sizes, self.npar, self.off)
        return np.linalg.lstsq(A, self.rhs, rcond=None)[0]

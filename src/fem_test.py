"""Convergence test of a mass-lumped tetrahedral element.

Laplace eigenproblem -Δu = λu on the unit cube with homogeneous Dirichlet
conditions, exact λ1 = 3π². Kuhn mesh: N^3 cubes, 6 tetrahedra each.
Stiffness matrices are integrated exactly; the mass matrix is the lumped one
(the element's quadrature weights). Reports the relative error of λ1 for each N
and the observed convergence rate. Also: element CFL proxy = largest eigenvalue
of M^-1 K on one reference element (no boundary conditions).

The element JSON must contain the space (pm or extras), the pattern and
orbit_representatives_barycentric / weights_per_node.
"""

import argparse
import json
from itertools import permutations
import numpy as np

from mlcore import Space, generators_from_spec, simplex_integral, orbit_types
from mlsearch import parse_partitions


def load_element(path):
    e = json.load(open(path))
    d = 3
    if "extras" in e:
        space = Space(d, gens=generators_from_spec(d, e["degree"], parse_partitions(e["extras"])))
    else:
        pm = tuple(int(x) for x in e["space"].split("U(")[1].split(")")[0].split(","))
        space = Space(d, pm=pm)
    ot = {o.name: o for o in orbit_types(d)}
    orbits = [ot[n] for n, k in e["pattern"] for _ in range(k)]
    X, W = [], []
    for o, t, w in zip(orbits, e["params"], e["weights_per_node"]):
        pts = o.points(np.array(t))
        X.append(pts)
        W.extend([w] * len(pts))
    return e, space, np.vstack(X), np.array(W)


def reference_matrices(space, X, W):
    """Lagrange basis coefficients and reference stiffness blocks S[a][b] (Cartesian
    reference coords xi = (l1,l2,l3), volume 1/6)."""
    basis = space.basis
    n = len(basis)
    V = space.eval_basis(X)  # V[i,k] = b_k(x_i)
    C = np.linalg.solve(V, np.eye(n))  # phi_j = sum_k C[k,j] b_k

    # derivative of b = l^alpha w.r.t. xi_a: alpha_a l^(alpha-e_a) - alpha_0 l^(alpha-e_0)
    def dmono(alpha, a):
        terms = []
        if alpha[a]:
            e = list(alpha)
            e[a] -= 1
            terms.append((alpha[a], tuple(e)))
        if alpha[0]:
            e = list(alpha)
            e[0] -= 1
            terms.append((-alpha[0], tuple(e)))
        return terms

    S = np.zeros((3, 3, n, n))
    dcache = {(k, a): dmono(basis[k], a + 1) for k in range(n) for a in range(3)}
    for a in range(3):
        for b in range(3):
            for k in range(n):
                for l in range(n):
                    s = 0.0
                    for c1, e1 in dcache[(k, a)]:
                        for c2, e2 in dcache[(l, b)]:
                            e = tuple(x + y for x, y in zip(e1, e2))
                            s += c1 * c2 * float(simplex_integral(e, 3))
                    S[a, b, k, l] = s / 6.0
    Sl = np.einsum("ki,abkl,lj->abij", C, S, C)
    return Sl


def consistent_mass(space, X):
    """Exact consistent mass matrix of the Lagrange basis on the reference element (volume 1/6)."""
    basis = space.basis
    n = len(basis)
    C = np.linalg.solve(space.eval_basis(X), np.eye(n))
    Mm = np.array([[float(simplex_integral(tuple(x + y for x, y in zip(a, b)), 3)) / 6.0
                    for b in basis] for a in basis])
    return C.T @ Mm @ C


def bary_decimal(X, plane=True):
    """Decimal barycentric rows. plane=True (default since F21): l1, l2, l3 are the exact binary floats
    and l0 = 1 - l1 - l2 - l3 exactly. The spaces mix monomial degrees, so off the plane sum(l) = 1 the
    monomial expansion of a Lagrange function differs from it; at degree 6 (|V^-1| ~ 1e10) the 1e-17
    offset of the old repr() rows moved Lagrange gradients by ~1e-9. plane=False: the old repr() rows."""
    from decimal import Decimal
    if not plane:
        return [[Decimal(repr(float(v))) for v in row] for row in X]
    out = []
    for row in X:
        x = [Decimal(float(v)) for v in row[1:]]
        out.append([1 - x[0] - x[1] - x[2]] + x)
    return out


def reference_matrices_hp(space, X, W, digits=40, mass=False, plane=True):
    """Same as reference_matrices (and consistent_mass) but computed in decimal arithmetic,
    so the Lagrange basis is not limited by the conditioning of the monomial Vandermonde."""
    from decimal import Decimal, getcontext
    getcontext().prec = digits
    basis = space.basis
    n = len(basis)
    Xd = bary_decimal(X, plane)

    def pw(x, e):
        return x ** e if e else Decimal(1)

    V = [[_prod(pw(x[i], a[i]) for i in range(4)) for a in basis] for x in Xd]
    # Gauss-Jordan inverse
    M = [row[:] + [Decimal(int(i == j)) for j in range(n)] for i, row in enumerate(V)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        inv = 1 / M[c][c]
        M[c] = [v * inv for v in M[c]]
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c]
                Mc = M[c]
                M[r] = [vr - f * vc for vr, vc in zip(M[r], Mc)]
    C = [row[n:] for row in M]  # C = V^-1, phi_j = sum_k C[k][j] b_k

    def dmono(alpha, a):
        terms = []
        if alpha[a]:
            e = list(alpha)
            e[a] -= 1
            terms.append((alpha[a], tuple(e)))
        if alpha[0]:
            e = list(alpha)
            e[0] -= 1
            terms.append((-alpha[0], tuple(e)))
        return terms

    def integ(e):
        f = simplex_integral(e, 3)
        return Decimal(f.numerator) / Decimal(f.denominator) / 6

    Cn = np.array([[float(0)] * n] * n, dtype=object)
    for i in range(n):
        for j in range(n):
            Cn[i, j] = C[i][j]
    Sl = np.zeros((3, 3, n, n))
    for a in range(3):
        for b in range(3):
            S = np.empty((n, n), dtype=object)
            for k in range(n):
                dk = dmono(basis[k], a + 1)
                for l in range(n):
                    s = Decimal(0)
                    for c1, e1 in dk:
                        for c2, e2 in dmono(basis[l], b + 1):
                            s += c1 * c2 * integ(tuple(x + y for x, y in zip(e1, e2)))
                    S[k, l] = s
            Sl[a, b] = (Cn.T.dot(S).dot(Cn)).astype(float)
    Mc = None
    if mass:
        Mm = np.empty((n, n), dtype=object)
        for k in range(n):
            for l in range(n):
                Mm[k, l] = integ(tuple(x + y for x, y in zip(basis[k], basis[l])))
        Mc = (Cn.T.dot(Mm).dot(Cn)).astype(float)
    return Sl, Mc


def _prod(it):
    r = None
    for v in it:
        r = v if r is None else r * v
    return r


def kuhn_mesh(N):
    tets = []
    h = 1.0 / N
    for i in range(N):
        for j in range(N):
            for k in range(N):
                o = np.array([i, j, k]) * h
                for perm in permutations(range(3)):
                    v = [o.copy()]
                    cur = o.copy()
                    for ax in perm:
                        cur = cur.copy()
                        cur[ax] += h
                        v.append(cur)
                    tets.append(np.array(v))
    return tets


def assemble(N, X, W, Sl, Mcons=None):
    tets = kuhn_mesh(N)
    keys = {}
    coords = []
    elem_dofs = []
    for T in tets:
        P = X @ T  # barycentric -> physical (rows of X sum to 1)
        dofs = []
        for p in P:
            key = tuple(np.round(p * 1e8).astype(np.int64))
            if key not in keys:
                keys[key] = len(coords)
                coords.append(p)
            dofs.append(keys[key])
        elem_dofs.append(np.array(dofs))
    coords = np.array(coords)
    ndof = len(coords)
    interior = np.all((coords > 1e-9) & (coords < 1 - 1e-9), axis=1)
    idx = -np.ones(ndof, dtype=int)
    idx[interior] = np.arange(interior.sum())
    n = interior.sum()
    K = np.zeros((n, n))
    M = np.zeros(n) if Mcons is None else np.zeros((n, n))
    for T, dofs in zip(tets, elem_dofs):
        B = (T[1:] - T[0]).T
        detB = abs(np.linalg.det(B))
        Binv = np.linalg.inv(B)
        G = Binv @ Binv.T
        Ke = detB * np.einsum("ab,abij->ij", G, Sl)
        Me = detB / 6.0 * W
        loc = idx[dofs]
        m = loc >= 0
        li = loc[m]
        K[np.ix_(li, li)] += Ke[np.ix_(m, m)]
        if Mcons is None:
            np.add.at(M, li, Me[m])
        else:
            M[np.ix_(li, li)] += (detB * Mcons)[np.ix_(m, m)]
    return K, M, ndof


def smallest_eig(K, M):
    if M.ndim == 2:
        L = np.linalg.cholesky(M)
        Li = np.linalg.inv(L)
        ev = np.linalg.eigvalsh(Li @ K @ Li.T)
        smallest_eig.lmax = ev[-1]
        return ev[0]
    s = 1.0 / np.sqrt(M)
    A = K * s[:, None] * s[None, :]
    if A.shape[0] <= 6000:
        ev = np.linalg.eigvalsh(A)
        smallest_eig.lmax = ev[-1]
        return ev[0]
    smallest_eig.lmax = None
    # power iteration on A^-1 (explicit inverse, one O(n^3) factorization)
    Ainv = np.linalg.inv(A)
    x = np.ones(A.shape[0])
    x /= np.linalg.norm(x)
    for _ in range(200):
        y = Ainv @ x
        x = y / np.linalg.norm(y)
    lam = x @ A @ x
    res = np.linalg.norm(A @ x - lam * x)
    print(f"   inverse iteration: eigen-residual {res:.2e}")
    return lam


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("element")
    ap.add_argument("--N", type=str, default="1,2")
    ap.add_argument("--mass", choices=["lumped", "consistent"], default="lumped")
    ap.add_argument("--hp", action="store_true", help="reference matrices in 40-digit decimal arithmetic")
    a = ap.parse_args()
    e, space, X, W = load_element(a.element)
    if a.hp:
        Sl, Mc = reference_matrices_hp(space, X, W, mass=(a.mass == "consistent"))
        Sl_f = reference_matrices(space, X, W)
        print(f"max |Sl(hp) - Sl(float)| / max|Sl| = {np.abs(Sl - Sl_f).max() / np.abs(Sl).max():.2e}")
    else:
        Sl = reference_matrices(space, X, W)
        Mc = consistent_mass(space, X) if a.mass == "consistent" else None
    # CFL proxy on the reference element (unit right tetrahedron, no BCs)
    Kref = np.einsum("ab,abij->ij", np.eye(3), Sl)
    Mref = W / 6.0
    s = 1 / np.sqrt(Mref)
    lmax = np.linalg.eigvalsh(Kref * s[:, None] * s[None, :])[-1]
    print(f"{e['name']}: nodes {len(W)}, reference-element lambda_max(M^-1 K) = {lmax:.4f}")
    exact = 3 * np.pi ** 2
    prev = None
    for N in [int(x) for x in a.N.split(",")]:
        K, M, ndof = assemble(N, X, W, Sl, Mc if a.mass == "consistent" else None)
        lam = smallest_eig(K, M)
        err = abs(lam - exact) / exact
        rate = "" if prev is None else f" rate {np.log(prev[1] / err) / np.log(N / prev[0]):.2f}"
        lm_ = smallest_eig.lmax
        cfl = "" if lm_ is None else f", lambda_max*h^2 {lm_ / N ** 2:.1f} (dt_max ~ 2/sqrt(lambda_max))"
        print(f"N={N}: dofs {ndof} (interior {K.shape[0]}), lambda1 {lam:.14f}, rel error {err:.3e}{rate}{cfl}",
              flush=True)
        prev = (N, err)


if __name__ == "__main__":
    main()


def bloch_lambda_max(X, W, Sl, thetas=None):
    """Largest eigenvalue of M^-1 K(theta) over Bloch phases on the periodic N=1 Kuhn mesh.

    Every node is interior, so this approximates lambda_max * h^2 of a large mesh.
    thetas default: all 8 combinations of {0, pi} per axis."""
    if thetas is None:
        thetas = [np.array(t) * np.pi for t in np.ndindex(2, 2, 2)]
    tets = kuhn_mesh(1)
    keys, dofs, shifts = {}, [], []
    for T in tets:
        P = X @ T
        canon = np.mod(np.round(P, 12), 1.0)
        sh = np.round(P - canon).astype(int)
        d = []
        for c in canon:
            k = tuple(np.round(c * 1e8).astype(np.int64))
            if k not in keys:
                keys[k] = len(keys)
            d.append(keys[k])
        dofs.append(np.array(d))
        shifts.append(sh)
    n = len(keys)
    M = np.zeros(n)
    Kes = []
    for T, d in zip(tets, dofs):
        B = (T[1:] - T[0]).T
        detB = abs(np.linalg.det(B))
        Bi = np.linalg.inv(B)
        Kes.append(detB * np.einsum("ab,abij->ij", Bi @ Bi.T, Sl))
        np.add.at(M, d, detB / 6.0 * W)
    s = 1 / np.sqrt(M)
    best = 0.0
    for th in thetas:
        K = np.zeros((n, n), dtype=complex)
        for Ke, d, sh in zip(Kes, dofs, shifts):
            ph = np.exp(1j * (sh @ th))
            # np.add.at, not K[np.ix_(d, d)] +=: on the N=1 periodic mesh one tet can hold two copies
            # of the same periodic node (vertices (0,0,0) and (1,1,1)); fancy-index += drops one of them.
            np.add.at(K, (d[:, None], d[None, :]), np.conj(ph)[:, None] * Ke * ph[None, :])
        ev = np.linalg.eigvalsh(K * s[:, None] * s[None, :])
        best = max(best, ev[-1])
    return best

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


def assemble(N, X, W, Sl):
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
    M = np.zeros(n)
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
        np.add.at(M, li, Me[m])
    return K, M, ndof


def smallest_eig(K, M):
    s = 1.0 / np.sqrt(M)
    A = K * s[:, None] * s[None, :]
    if A.shape[0] <= 6000:
        ev = np.linalg.eigvalsh(A)
        smallest_eig.lmax = ev[-1]
        return ev[0]
    smallest_eig.lmax = None
    # inverse iteration with a dense Cholesky factor
    L = np.linalg.cholesky(A)
    x = np.ones(A.shape[0])
    lam = 0.0
    for _ in range(60):
        y = np.linalg.solve(L.T, np.linalg.solve(L, x))
        nl = (x @ x) / (x @ y)
        x = y / np.linalg.norm(y)
        if abs(nl - lam) < 1e-15 * nl:
            break
        lam = nl
    return x @ A @ x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("element")
    ap.add_argument("--N", type=str, default="1,2")
    a = ap.parse_args()
    e, space, X, W = load_element(a.element)
    Sl = reference_matrices(space, X, W)
    # CFL proxy on the reference element (unit right tetrahedron, no BCs)
    Kref = np.einsum("ab,abij->ij", np.eye(3), Sl)
    Mref = W / 6.0
    s = 1 / np.sqrt(Mref)
    lmax = np.linalg.eigvalsh(Kref * s[:, None] * s[None, :])[-1]
    print(f"{e['name']}: nodes {len(W)}, reference-element lambda_max(M^-1 K) = {lmax:.4f}")
    exact = 3 * np.pi ** 2
    prev = None
    for N in [int(x) for x in a.N.split(",")]:
        K, M, ndof = assemble(N, X, W, Sl)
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

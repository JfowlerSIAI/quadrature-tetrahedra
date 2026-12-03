"""Minimise the reference-element lambda_max(M^-1 K) along the solution family of a valid element,
keeping all feasibility margins >= a floor. Finite-difference gradient in the tangent space of
F(z) = 0, backtracking line search, Gauss-Newton correction back onto the family.

The monomial stiffness integrals are node-independent and are precomputed once, so one
evaluation is a Vandermonde solve plus a symmetric eigenproblem.
usage: p6_lmax.py maxmin_results.json z_start.json out.json [--floor 0.005] [--steps 200]
"""
import argparse, json, time
import numpy as np
from maxmin import setup, _G, margins, correct
from mlcore import simplex_integral


def stiffness_trace(space):
    basis = space.basis
    n = len(basis)

    def dmono(alpha, a):
        t = []
        if alpha[a]:
            e = list(alpha); e[a] -= 1; t.append((alpha[a], tuple(e)))
        if alpha[0]:
            e = list(alpha); e[0] -= 1; t.append((-alpha[0], tuple(e)))
        return t
    cache = {}
    def integ(e):
        if e not in cache:
            cache[e] = float(simplex_integral(e, 3))
        return cache[e]
    D = [[dmono(basis[k], a) for a in range(1, 4)] for k in range(n)]
    S = np.zeros((n, n))
    for k in range(n):
        for l in range(k, n):
            s = 0.0
            for a in range(3):
                for c1, e1 in D[k][a]:
                    for c2, e2 in D[l][a]:
                        s += c1 * c2 * integ(tuple(x + y for x, y in zip(e1, e2)))
            S[k, l] = S[l, k] = s / 6.0
    return S


def lmax(space, S, X, W):
    C = np.linalg.solve(space.eval_basis(X), np.eye(len(W)))
    K = C.T @ S @ C
    s = 1 / np.sqrt(W / 6.0)
    return float(np.linalg.eigvalsh(K * s[:, None] * s[None, :])[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("zfile"); ap.add_argument("out")
    ap.add_argument("--floor", type=float, default=0.005)
    ap.add_argument("--steps", type=int, default=200)
    a = ap.parse_args()
    data = json.load(open(a.src)); setup(data["spec"])
    prob, space = _G["prob"], _G["space"]
    t0 = time.time(); S = stiffness_trace(space); print(f"stiffness integrals {time.time()-t0:.0f}s", flush=True)
    z = np.array(json.load(open(a.zfile)))

    def f(z):
        m = margins(prob, z)[0].min()
        if m < a.floor:
            return np.inf
        X, W = prob.nodes(z)
        return np.log(lmax(space, S, X, W))

    def move(z, dz):
        zn, ok = correct(prob, z + dz)
        return zn if ok else None

    fz = f(z); hist = [float(np.exp(fz))]; print("start", np.exp(fz), flush=True)
    h, step = 1e-5, 0.02
    for it in range(a.steps):
        _, J = prob.residual_jac(z)
        _, s, Vt = np.linalg.svd(J)
        N = Vt[int((s > s[0] * 1e-12).sum()):].T
        g = np.zeros(N.shape[1])
        for j in range(N.shape[1]):
            zp, zm = move(z, h * N[:, j]), move(z, -h * N[:, j])
            g[j] = (f(zp) - f(zm)) / (2 * h) if zp is not None and zm is not None else 0.0
        if not np.all(np.isfinite(g)):
            g[~np.isfinite(g)] = 0.0
        d = -N @ g / (np.linalg.norm(g) + 1e-300)
        acc = False
        while step > 1e-6:
            zn = move(z, step * d)
            if zn is not None:
                fn = f(zn)
                if fn < fz:
                    z, fz, acc = zn, fn, True
                    step = min(step * 2, 0.2)
                    break
            step *= 0.5
        hist.append(float(np.exp(fz)))
        print(f"it {it}: lmax {np.exp(fz):.6g} |g| {np.linalg.norm(g):.3g} step {step:.2g} "
              f"margin {margins(prob, z)[0].min():.4g}", flush=True)
        if not acc:
            break
        json.dump({"lmax": float(np.exp(fz)), "history": hist, "z": list(map(float, z)),
                   "floor": a.floor}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

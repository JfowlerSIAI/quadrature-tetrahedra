"""Lower bound on Bloch lambda_max over every bubble redesign of an element (fixed nodes, weights, trace).

Any space reachable by spaceopt.py (interior bubbles and bubble corrections of the lifts) has the same
boundary traces: the face trace space and its nodal basis on the boundary nodes do not change. For a
mesh vector v that is zero at every interior node, u = sum v_i phi_i has a fixed boundary trace, so its
energy is at least that of the harmonic extension of the trace. Hence, with lumped (diagonal) mass,
    lambda_max(M^-1 K(theta)) >= max_v  v_b^* S_h(theta) v_b / v_b^* M_b v_b,
where S_h is the per-element Schur complement of the stiffness onto the boundary Lagrange functions
after eliminating all bubbles. The harmonic extension is approximated by bubbles b * P_k; the Schur
complement decreases monotonically to the true one as k grows, so the printed values converge to the
bound from above. Reported for k = --ks.

usage (from src/): bubble_bound.py ELEMENT.json [--ks 5,6,7,8] [--out FILE]
"""
import argparse
import json
import os
import numpy as np
from scipy.linalg import eigh

from mlcore import monomials, orbit_types
from fem_test import load_element, kuhn_mesh
from spaceopt import Setup, homog_vec, stiffness_monomials

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "scratch")


def raise_degree(rows, mons, D2, col2):
    """Rows of homogeneous coefficients in degree-D monomials -> degree D2 (multiply by (sum x)^(D2-D))."""
    T = np.array([homog_vec(m, D2, col2) for m in mons])  # (nm, nm2)
    return rows @ T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("element")
    ap.add_argument("--ks", default="5,6,7,8")
    ap.add_argument("--out")
    a = ap.parse_args()
    st = Setup(a.element, 5, CACHE)  # D = 9; any admissible space has the same boundary traces
    e, X, W = st.e, st.X, st.W
    c = np.random.default_rng(0).standard_normal(st.nparams)
    U = st.space_rows(c)
    Phi = np.linalg.solve(st.MX @ U.T, np.eye(st.n)).T @ U  # Lagrange basis, degree-9 rows
    ot = {o.name: o for o in orbit_types(3)}
    orbs = [ot[n_] for n_, k_ in e["pattern"] for _ in range(k_)]
    interior = np.concatenate([np.full(o.size, o.dim_face == 3) for o in orbs])
    bnd = np.where(~interior)[0]
    # full-space Bloch lambda_max of this (original-equivalent) space, for reference
    from fem_test import bloch_lambda_max
    Sl0 = np.einsum("ik,abkl,jl->abij", Phi, st.S, Phi, optimize=True)
    lm_full = bloch_lambda_max(X, W, Sl0)
    print(f"{e['name']}: {st.n} nodes, {len(bnd)} on the boundary; Bloch lambda_max of the space {lm_full:.5g}", flush=True)
    out = {"element": e["name"], "lambda_max_space": float(lm_full), "bounds": {}}
    tets = kuhn_mesh(1)
    for k in [int(x) for x in a.ks.split(",")]:
        D2 = max(st.D, 4 + k)
        mons2 = monomials(D2, 4)
        col2 = {m: i for i, m in enumerate(mons2)}
        Pb = raise_degree(Phi[bnd], st.mons, D2, col2) if D2 > st.D else Phi[bnd]
        bub = np.array([homog_vec(tuple(1 + v for v in beta), D2, col2) for d in range(k + 1) for beta in monomials(d, 4)])
        S2 = stiffness_monomials(mons2, os.path.join(CACHE, f"stiff_mon_D{D2}.npy"))
        # orthonormalize the bubbles in the energy of the reference element (well conditioned elimination)
        Kbb = np.einsum("ik,aakl,jl->ij", bub, S2, bub, optimize=True)
        ev, V = np.linalg.eigh(Kbb)
        keep = ev > 1e-13 * ev[-1]
        Bo = (V[:, keep] / np.sqrt(ev[keep])).T @ bub
        F = np.vstack([Pb, Bo])
        SF = np.einsum("ik,abkl,jl->abij", F, S2, F, optimize=True)
        nb = len(bnd)
        # periodic assembly on boundary DOFs only (as p6_dispersion.bloch_ops)
        Xb, Wb = X[bnd], W[bnd]
        keys, dofs, shifts, Kes = {}, [], [], []
        M = None
        for T in tets:
            P = Xb @ T
            canon = np.mod(np.round(P, 12), 1.0)
            sh = np.round(P - canon).astype(int)
            d = []
            for cc in canon:
                kk = tuple(np.round(cc * 1e8).astype(np.int64))
                keys.setdefault(kk, len(keys))
                d.append(keys[kk])
            B = (T[1:] - T[0]).T
            detB = abs(np.linalg.det(B))
            Bi = np.linalg.inv(B)
            Ke = detB * np.einsum("ab,abij->ij", Bi @ Bi.T, SF)
            A11, A12, A22 = Ke[:nb, :nb], Ke[:nb, nb:], Ke[nb:, nb:]
            Kes.append(A11 - A12 @ np.linalg.solve(A22, A12.T))
            dofs.append(np.array(d))
            shifts.append(sh)
        n = len(keys)
        Mv = np.zeros(n)
        for T, d in zip(tets, dofs):
            B = (T[1:] - T[0]).T
            np.add.at(Mv, d, abs(np.linalg.det(B)) / 6.0 * Wb)
        s = 1 / np.sqrt(Mv)
        best = 0.0
        for th in [np.array(t) * np.pi for t in np.ndindex(2, 2, 2)]:
            K = np.zeros((n, n), complex)
            for Ke, d, sh in zip(Kes, dofs, shifts):
                ph = np.exp(1j * (sh @ th))
                np.add.at(K, (d[:, None], d[None, :]), np.conj(ph)[:, None] * Ke * ph[None, :])
            best = max(best, eigh(K * s[:, None] * s[None, :], eigvals_only=True)[-1])
        print(f"  bubbles b*P_{k} ({Bo.shape[0]} after orthonormalization): bound {best:.5g} "
              f"({best / lm_full:.3f} of the space's)", flush=True)
        out["bounds"][str(k)] = float(best)
        if a.out:
            json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

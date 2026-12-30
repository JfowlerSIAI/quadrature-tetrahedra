"""Optimize the interior bubble space of a mass-lumped tetrahedron for the time step.

With the nodes X and weights W fixed, the accuracy condition
    Q(u q) = integral(u q)   for all q in P_{p-2}
is linear in u. Interior bubbles (multiples of b = x0 x1 x2 x3) vanish on the
boundary, so replacing the element's bubble space B by another admissible one
B' keeps conformity and accuracy, provided:
  * B' contains the bubbles of P_p (b * P_{p-4}), so that P_p is still in U,
  * B' carries the same symmetry representation as the interior nodes, and
  * the interior nodes are unisolvent for B'.
Construction: for every interior node orbit o with stabilizer H_o, pick one
admissible H_o-invariant bubble f_o; its 24 images span a copy of the permutation
representation of that orbit. B' is the sum of these spans. The free coefficients
of the f_o are optimized to minimize lambda_max(M_lumped^-1 K) on the N=1 Kuhn mesh
(a proxy for the largest stable time step).

The boundary part of U (P_p plus the face generators) is kept as it is.
"""

import argparse
import json
import os
import time
from itertools import permutations
import numpy as np

from mlcore import monomials, multinomial, simplex_integral, orbit_types, generators_from_spec, Space
from mlsearch import parse_partitions
from fem_test import load_element, assemble, bloch_lambda_max

G = list(permutations(range(4)))


def homog_vec(alpha, D, col):
    v = np.zeros(len(col))
    k = D - sum(alpha)
    for kap in monomials(k, 4):
        e = tuple(a + b for a, b in zip(alpha, kap))
        v[col[e]] += multinomial(kap)
    return v


def act(g, v, mons, col):
    """(g.f)(x) = f(x_g): permute exponents."""
    out = np.zeros_like(v)
    for i, m in enumerate(mons):
        if v[i]:
            out[col[tuple(m[g[j]] for j in range(4))]] += v[i]
    return out


def perm_matrices(mons, col):
    Ps = []
    n = len(mons)
    for g in G:
        idx = np.array([col[tuple(m[g[j]] for j in range(4))] for m in mons])
        P = np.zeros((n, n))
        P[idx, np.arange(n)] = 1.0
        Ps.append(P)
    return Ps


def stiffness_monomials(mons, cache):
    """S[a,b,i,j] = integral over the reference tet (volume 1/6) of d_a m_i d_b m_j,
    reference coordinates xi = (x1, x2, x3), x0 = 1 - sum."""
    if cache and os.path.exists(cache):
        return np.load(cache)
    n = len(mons)
    intc = {}

    def integ(e):
        if e not in intc:
            intc[e] = float(simplex_integral(e, 3)) / 6.0
        return intc[e]

    def dm(alpha, a):
        t = []
        if alpha[a]:
            e = list(alpha)
            e[a] -= 1
            t.append((alpha[a], tuple(e)))
        if alpha[0]:
            e = list(alpha)
            e[0] -= 1
            t.append((-alpha[0], tuple(e)))
        return t

    D = [[dm(m, a + 1) for a in range(3)] for m in mons]
    S = np.zeros((3, 3, n, n))
    for i in range(n):
        for j in range(i, n):
            for a in range(3):
                for b in range(3):
                    s = 0.0
                    for c1, e1 in D[i][a]:
                        for c2, e2 in D[j][b]:
                            s += c1 * c2 * integ(tuple(x + y for x, y in zip(e1, e2)))
                    S[a, b, i, j] = s
                    S[b, a, j, i] = s
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.save(cache, S)
    return S



IRREPS = ["triv", "sign", "two", "std", "stdsign"]
IRREP_DIM = {"triv": 1, "sign": 1, "two": 2, "std": 3, "stdsign": 3}
# classes by cycle type: (1,1,1,1), (1,1,2), (2,2), (1,3), (4,)
IRREP_CHAR = {
    "triv": {(1, 1, 1, 1): 1, (1, 1, 2): 1, (2, 2): 1, (1, 3): 1, (4,): 1},
    "sign": {(1, 1, 1, 1): 1, (1, 1, 2): -1, (2, 2): 1, (1, 3): 1, (4,): -1},
    "two": {(1, 1, 1, 1): 2, (1, 1, 2): 0, (2, 2): 2, (1, 3): -1, (4,): 0},
    "std": {(1, 1, 1, 1): 3, (1, 1, 2): 1, (2, 2): -1, (1, 3): 0, (4,): -1},
    "stdsign": {(1, 1, 1, 1): 3, (1, 1, 2): -1, (2, 2): -1, (1, 3): 0, (4,): 1},
}


def cycle_type(g):
    seen, ct = set(), []
    for i in range(4):
        if i in seen:
            continue
        j, L = i, 0
        while j not in seen:
            seen.add(j)
            j = g[j]
            L += 1
        ct.append(L)
    return tuple(sorted(ct))


def _parity(g):
    return sum(1 for i in range(4) for j in range(i + 1, 4) if g[i] > g[j]) % 2


# subgroups K on which the irrep has a one-dimensional fixed space
IRREP_SUBGROUP = {
    "triv": lambda: G,
    "sign": lambda: [g for g in G if _parity(g) == 0],
    "two": lambda: _generated([(1, 0, 2, 3), (2, 3, 0, 1), (0, 1, 3, 2)]),  # D4 containing V4
    "std": lambda: [g for g in G if g[3] == 3],  # S3 fixing vertex 3
    "stdsign": lambda: _generated([(1, 2, 3, 0)]),  # C4
}


def _generated(gens):
    S = {(0, 1, 2, 3)}
    frontier = list(S)
    while frontier:
        h = frontier.pop()
        for g in gens:
            k = tuple(h[g[i]] for i in range(4))
            if k not in S:
                S.add(k)
                frontier.append(k)
    return sorted(S)


def irrep_multiplicities(char):
    """char: dict cycle_type -> trace. Returns multiplicities (class sizes 1,6,3,8,6)."""
    sizes = {(1, 1, 1, 1): 1, (1, 1, 2): 6, (2, 2): 3, (1, 3): 8, (4,): 6}
    out = {}
    for r in IRREPS:
        v = sum(sizes[c] * char[c] * IRREP_CHAR[r][c] for c in sizes) / 24.0
        out[r] = int(round(v))
        assert abs(v - out[r]) < 1e-6, (r, v)
    return out


def subspace_character(Q, Ps):
    Q = orth(Q)
    ch = {}
    for g, P in zip(G, Ps):
        ch.setdefault(cycle_type(g), float(np.trace(Q @ P @ Q.T)))
    return ch


def interior_character(int_orbits):
    """Permutation character of the interior nodes (count fixed nodes of each class)."""
    ch = {}
    for g in G:
        c = cycle_type(g)
        if c in ch:
            continue
        ch[c] = sum(size * sum(1 for h in H if True) / 24.0 * 0 for _, size, H in int_orbits)
        # fixed points of g on G/H = number of cosets xH with g x H = x H
        tot = 0
        for _, size, H in int_orbits:
            Hs = set(H)
            reps = []
            for x in G:
                if not any(_comp(_inv(y), x) in Hs for y in reps):
                    reps.append(x)
            tot += sum(1 for x in reps if _comp(_comp(_inv(x), g), x) in Hs)
        ch[c] = tot
    return ch


def _comp(a, b):
    """(a o b)(i) = a[b[i]]"""
    return tuple(a[b[i]] for i in range(4))


def _inv(a):
    r = [0] * 4
    for i, v in enumerate(a):
        r[v] = i
    return tuple(r)


def orth(A):
    u, s, vt = np.linalg.svd(np.atleast_2d(A), full_matrices=False)
    return vt[s > 1e-9 * s[0]]


def intersect(A, B):
    """Orthonormal basis of rowspace(A) intersected with rowspace(B)."""
    QA, QB = orth(A), orth(B)
    M = np.vstack([QA, -QB])
    u, s, vt = np.linalg.svd(M.T, full_matrices=True)
    null = vt[(len(s) - (s > 1e-9 * s[0]).sum()) * 0 + int((s > 1e-9 * s[0]).sum()):]
    if null.shape[0] == 0:
        return np.zeros((0, A.shape[1]))
    return orth(null[:, :QA.shape[0]] @ QA)


class Setup:
    def __init__(self, element, kmax, cache_dir, face_moves=False, objective="bloch", kref=(2.0, 3.0), rule=None):
        self.objective = objective
        self.kref = tuple(kref)
        self.rule = rule
        e, space, X, W = load_element(element)
        self.e, self.X, self.W = e, X, W
        p = e["degree"]
        self.p = p
        self.D = 4 + kmax
        self.mons = monomials(self.D, 4)
        self.col = {m: i for i, m in enumerate(self.mons)}
        nm = len(self.mons)
        # fixed part: P_p. Lift orbits: generator orbits of the element space with support 3
        # (face functions extended into the interior). Each lift orbit gets an admissible
        # bubble correction invariant under the stabilizer of its representative monomial.
        self.n = space.dim
        self.P5 = np.array([homog_vec(a, self.D, self.col) for a in monomials(p, 4)])
        lift_reps = {}
        for a in space.gens:
            # support 3: face generators; support 2: edge generators of edge-enriched spaces (p1 > p)
            if sum(1 for v in a if v > 0) in (2, 3) and sum(a) > p:
                key = tuple(sorted(a, reverse=True))
                if key not in lift_reps:
                    lift_reps[key] = a
        self.lifts = []
        for key, a in sorted(lift_reps.items()):
            H = [g for g in G if tuple(a[g[j]] for j in range(4)) == a]
            self.lifts.append((key, homog_vec(a, self.D, self.col), H))
        # interior node orbits and stabilizers
        ot = {o.name: o for o in orbit_types(3)}
        orbs = [ot[n_] for n_, k_ in e["pattern"] for _ in range(k_)]
        self.int_orbits = []
        for o, t in zip(orbs, e["params"]):
            if o.dim_face == 3:
                rep = o.rep(np.array(t))
                H = [g for g in G if np.allclose(rep[list(g)], rep)]
                self.int_orbits.append((o.name, o.size, H))
        self.nint = sum(s_ for _, s_, _ in self.int_orbits)
        # pool: b * P_kmax, homogenized
        bub = [tuple(1 + v for v in beta) for d in range(kmax + 1) for beta in monomials(d, 4)]
        pool = np.array([homog_vec(a, self.D, self.col) for a in bub])
        # the homogenized b * P_kmax rows are linearly dependent (lower degrees lie in the span of degree kmax);
        # at D = 13 their SVD keeps noise rows (s ~ 1e-10 s_0) that leak ~1e-5 into the face trace. The exact span is
        # that of the degree-D monomials with every exponent >= 1, so drop every other column (a no-op in exact
        # arithmetic)
        pool[:, [i for i, m in enumerate(self.mons) if min(m) == 0]] = 0.0
        u_, s_, vt_ = np.linalg.svd(pool, full_matrices=False)
        pool = vt_[s_ > 1e-10 * s_[0]]
        self.Ps = perm_matrices(self.mons, self.col)
        # admissibility: E(f q) = sum_i W_i f(X_i) q(X_i) - int f q, q in P_{p-2}
        MX = np.prod(X[:, None, :] ** np.array(self.mons, dtype=float)[None], axis=2)  # (nodes, nm)
        self.MX = MX
        rows = []
        for q in monomials(p - 2, 4):
            qv = np.prod(X ** np.array(q, dtype=float), axis=1)
            exact = np.array([float(simplex_integral(tuple(a + b for a, b in zip(m, q)), 3)) for m in self.mons])
            rows.append((W * qv) @ MX - exact)
        self.Emat = np.array(rows)
        self.adm = {}

        def admissible(H):
            key = tuple(sorted(H))
            if key not in self.adm:
                R = sum(self.Ps[G.index(g)] for g in H) / len(H)
                inv = pool @ R.T
                u, s, vt = np.linalg.svd(inv, full_matrices=False)
                inv = vt[s > 1e-10 * s[0]]
                M = self.Emat @ inv.T
                u2, s2, vt2 = np.linalg.svd(M)
                rank = int((s2 > 1e-10 * max(s2[0], 1e-300)).sum())
                self.adm[key] = vt2[rank:] @ inv
            return self.adm[key]

        def admissible_face(H, key):
            """Admissible H-invariant functions in bubbles + face functions on the support of the
            lift representative (x_S * m(x_S), vanishing on the other faces)."""
            rep = [a for kk, v, HH in self.lifts if kk == key]
            a0 = lift_reps[key]
            S = [i for i in range(4) if a0[i] > 0]
            # face functions x_i x_j x_k m on the lift's face, or for an edge lift on both faces through
            # its edge; they vanish on every edge, so edge traces never change
            faces = [S] if len(S) == 3 else [sorted(S + [t]) for t in range(4) if t not in S]
            facef = []
            for Sf in faces:
                for d in range(0, self.D - 3 + 1):
                    for m in monomials(d, 3):
                        e = [0, 0, 0, 0]
                        for idx, i in enumerate(Sf):
                            e[i] = 1 + m[idx]
                        facef.append(homog_vec(tuple(e), self.D, self.col))
            P2 = np.vstack([pool, np.array(facef)])
            u_, s_, vt_ = np.linalg.svd(P2, full_matrices=False)
            P2 = vt_[s_ > 1e-10 * s_[0]]
            R = sum(self.Ps[G.index(g)] for g in H) / len(H)
            inv = P2 @ R.T
            u, s, vt = np.linalg.svd(inv, full_matrices=False)
            inv = vt[s > 1e-10 * s[0]]
            M = self.Emat @ inv.T
            u2, s2, vt2 = np.linalg.svd(M)
            rank = int((s2 > 1e-10 * max(s2[0], 1e-300)).sum())
            return vt2[rank:] @ inv

        # check: the canonical lifts must themselves be admissible
        for key, v, H in self.lifts:
            res = np.abs(self.Emat @ v).max() / np.abs(v).max()
            assert res < 1e-9, ("lift not admissible", key, res)
        base = np.vstack([self.P5] + [np.array([P @ v for P in self.Ps]) for _, v, _ in self.lifts])
        r0 = np.linalg.matrix_rank(base, tol=1e-9 * np.abs(base).max())
        self.r0 = r0
        # forced bubbles = span(P_p + lifts) intersected with the bubble space
        Fsp = intersect(orth(base), pool)
        int_char = interior_character(self.int_orbits)
        m_int = irrep_multiplicities(int_char)
        m_F = irrep_multiplicities(subspace_character(Fsp, self.Ps))
        self.need = {r: m_int[r] - m_F[r] for r in IRREPS}
        assert all(v >= 0 for v in self.need.values()), (m_int, m_F)
        assert r0 + sum(self.need[r] * IRREP_DIM[r] for r in IRREPS) == self.n, (r0, self.need)
        # admissible bubbles (all symmetries)
        M = self.Emat @ pool.T
        u2, s2, vt2 = np.linalg.svd(M)
        rank = int((s2 > 1e-10 * s2[0]).sum())
        Afull = vt2[rank:] @ pool
        self.slots = []
        off = 0
        for key, v, H in self.lifts:
            A = admissible(H) if not face_moves else admissible_face(H, key)
            self.slots.append(("lift", key, v, A, off))
            off += A.shape[0]
        for r in IRREPS:
            if not self.need[r]:
                continue
            Pr = sum(IRREP_CHAR[r][cycle_type(g)] * self.Ps[i] for i, g in enumerate(G)) * IRREP_DIM[r] / 24.0
            K = [g for g in G if g in IRREP_SUBGROUP[r]()]
            RK = sum(self.Ps[G.index(g)] for g in K) / len(K)
            V = Afull @ Pr.T @ RK.T
            u, sv, vt = np.linalg.svd(V, full_matrices=False)
            # rowspace(Afull) is S4-invariant and Pr RK is a projector, so the singular values of V are 0 or 1; at
            # D = 13 noise values of ~4e-9 passed a 1e-9 cut and leaked ~1e-5 into the face trace
            A = vt[sv > 1e-6 * max(sv[0], 1e-300)] if V.size and sv[0] > 0 else np.zeros((0, len(self.mons)))
            for copy in range(self.need[r]):
                self.slots.append(("irrep", f"{r}#{copy}", None, A, off))
                off += A.shape[0]
        self.m_int, self.m_F = m_int, m_F
        # relations among P_p and the lift images must survive the corrections:
        # for every left-null vector a of [P_p; g.v_o], sum_{o,g} a_{o,g} g.f_o = 0.
        imgs = [np.array([P @ v for P in self.Ps]) for _, v, _ in self.lifts]
        Bfull = np.vstack([self.P5] + imgs)
        u, s_, vt = np.linalg.svd(Bfull.T, full_matrices=True)
        rk = int((s_ > 1e-9 * s_[0]).sum())
        rel = vt[rk:]  # (nrel, rows)
        # trace relations on the face x3 = 0 (conformity: trace dimension must not grow)
        self.face_idx = np.array([i for i, m in enumerate(self.mons) if m[3] == 0])
        Bf = Bfull[:, self.face_idx]
        u, s_, vt = np.linalg.svd(Bf.T, full_matrices=True)
        rkf = int((s_ > 1e-9 * s_[0]).sum())
        relf = vt[rkf:]
        self.face_trace_dim = rkf
        nl = sum(A.shape[0] for k, _, _, A, _ in self.slots if k == "lift")
        cols = []
        for j in range(nl):
            c = np.zeros(nl)
            c[j] = 1.0
            # images of the corrections for unit parameter j
            fimg = []
            o = 0
            for k, _, v, A, _off in self.slots:
                if k != "lift":
                    continue
                f = c[o:o + A.shape[0]] @ A
                fimg.append(np.array([P @ f for P in self.Ps]))
                o += A.shape[0]
            Fj = np.vstack([np.zeros_like(self.P5)] + fimg)
            cols.append(np.concatenate([(rel @ Fj).ravel(), (relf @ Fj[:, self.face_idx]).ravel()]))
        Cm = np.array(cols).T  # (nrel*nm, nl)
        if Cm.size:
            # only V is needed; with rows >= cols the thin SVD has the same (square) V and avoids an
            # (nrows x nrows) U, which is ~21 GB at degree 6
            u, s_, vt = np.linalg.svd(Cm, full_matrices=Cm.shape[0] < Cm.shape[1])
            rk = int((s_ > 1e-9 * max(s_[0], 1e-300)).sum())
            self.cm_sv = s_
            self.Nlift = vt[rk:].T  # (nl, nfree)
        else:
            self.Nlift = np.zeros((nl, 0))
        self.nlift = nl
        self.nrel = rel.shape[0]
        self.nraw = off
        self.nparams = self.Nlift.shape[1] + (off - self.nlift)
        self.r0 = r0
        self.S = stiffness_monomials(self.mons, os.path.join(cache_dir, f"stiff_mon_D{self.D}.npy"))
        self.Gq = None
        if rule:  # F26: stiffness by this quadrature rule instead of exact integration (it must satisfy C8 for U)
            from stiffness_verify import load_rule
            from stiffness_search import gradient_matrix

            class _B:
                basis = self.mons
            _, Xq, Wq = load_rule(rule)
            self.Gq, self.Wq, self.nq = gradient_matrix(_B, Xq), np.asarray(Wq, float), len(Wq)
            self.Xq_rule, self.Wq_rule = Xq, Wq
        self.hp = None
        if objective == "rate":
            # dd rate objective (bloch_hp/space_hp): n * sqrt(lambda_max) * Cmax^(2/p), Cmax the worst
            # |delta|/kh^(2p) over kref and the 14 rate directions, delta from dd Rayleigh quotients
            from bloch_hp import BlochHP
            self.hp = BlochHP(element)

    def expand(self, y):
        k = self.Nlift.shape[1]
        return np.concatenate([self.Nlift @ y[:k], y[k:]])

    def space_rows(self, y, slots=None):
        c = self.expand(y)
        slots = slots or self.slots
        rows = [self.P5]
        for kind, name, v, A, off in slots:
            f = c[off:off + A.shape[0]] @ A if A.shape[0] else 0.0
            g = (v + f) if kind == "lift" else f
            if kind != "lift" and not np.any(g):
                return None
            rows.append(np.array([P @ g for P in self.Ps]))
        R = np.vstack(rows)
        u, s, vt = np.linalg.svd(R, full_matrices=False)
        k = int((s > 1e-9 * s[0]).sum())
        return vt[:k]

    def evaluate(self, c, N=1):
        U = self.space_rows(c)
        if U is None or U.shape[0] != self.n:
            return np.inf, "dimension"
        st_ = np.linalg.svd(U[:, self.face_idx], compute_uv=False)
        if int((st_ > 1e-9 * st_[0]).sum()) != self.face_trace_dim:
            return np.inf, "face trace"
        V = self.MX @ U.T  # (nodes, n): V[i,k] = u_k(X_i)
        sv = np.linalg.svd(V, compute_uv=False)
        if sv[-1] / sv[0] < 1e-13:
            return np.inf, "unisolvence"
        Cl = np.linalg.solve(V, np.eye(self.n))  # Lagrange: phi_j = sum_k Cl[k,j] u_k
        Phi = Cl.T @ U  # (n, nm) Lagrange basis coefficients
        if self.Gq is None:
            Sl = np.einsum("ik,abkl,jl->abij", Phi, self.S, Phi, optimize=True)
        else:
            G = self.Gq @ Phi.T  # (3 nq, n): Lagrange gradients at the rule points
            sg = np.linalg.svd(G / np.maximum(np.linalg.norm(G, axis=0), 1e-300), compute_uv=False)
            if not sg[-2] > 1e3 * max(sg[-1], 1e-14 * sg[0]):
                return np.inf, "C7"
            nq = self.nq
            Gs = [G[a * nq:(a + 1) * nq] for a in range(3)]
            Sl = np.array([[(Gs[a] * self.Wq[:, None]).T @ Gs[b] / 6.0 for b in range(3)] for a in range(3)])
            Sl = 0.5 * (Sl + Sl.transpose(0, 1, 3, 2))
        if self.objective == "rate":
            return self._rate(U)
        if self.objective == "score":
            # n_cell * sqrt(lambda_max) * e^(2/p), e guarded as in p6_anneal.score: the worst asymptotic
            # constant over kref, so a sign change of the error near one kh cannot fake a small score
            from scipy.linalg import eigh
            from p6_dispersion import bloch_ops, DIRS
            A, ncell = bloch_ops(self.X, self.W, Sl)
            lm = max(eigh(A(np.array(t) * np.pi), eigvals_only=True)[-1] for t in np.ndindex(2, 2, 2))
            kr = self.kref
            err = max(abs(eigh(A(k * d), eigvals_only=True, subset_by_index=[0, 0])[0] - k * k) / (k * k)
                      * (kr[-1] / k) ** (2 * self.p) for k in kr for d in DIRS)
            self.last = {"lambda1_rel_err": float("nan"), "uni": sv[-1] / sv[0], "lambda_max": lm, "e": err}
            return ncell * np.sqrt(lm) * err ** (2 / self.p), ""
        if self.objective == "bloch":
            v = bloch_lambda_max(self.X, self.W, Sl)
            self.last = {"lambda1_rel_err": float("nan"), "uni": sv[-1] / sv[0]}
            return v, ""
        K, M, _ = assemble(N, self.X, self.W, Sl)
        s = 1 / np.sqrt(M)
        ev = np.linalg.eigvalsh(K * s[:, None] * s[None, :])
        self.last = {"lambda1_rel_err": abs(ev[0] - 3 * np.pi ** 2) / (3 * np.pi ** 2), "uni": sv[-1] / sv[0],
                     "Phi": Phi}
        return ev[-1] / N ** 2, ""


def _rate_eval(st, U):
    from space_hp import lagrange_monomial_coeffs, space_stiffness_dd
    from bloch_hp import rate_summary
    hp = st.hp
    if st.rule is None:
        Ks, Sl = space_stiffness_dd(hp, st.X, U, st.mons, None)
    else:
        class _Sp:
            basis = st.mons
        hp.space = _Sp
        hp.Chi, hp.Clo = lagrange_monomial_coeffs(st.X, U, st.mons)
        Ks, Sl = hp.stiffness(st.Xq_rule, st.Wq_rule)
    delta, lm = hp.dispersion(Ks, Sl, st.kref)
    r = rate_summary(delta, st.kref, st.p, hp.n, lm, st.kref)
    st.last = {"lambda1_rel_err": float("nan"), "uni": np.nan, "lambda_max": lm, "e": r["Cmax"], "C": r["C"]}
    return r["score"], ""


Setup._rate = lambda self, U: _rate_eval(self, U)


def _qr_pivot(A):
    """Column-pivoted QR (Businger-Golub) returning (Q, R, perm)."""
    A = A.copy().astype(float)
    m, n = A.shape
    perm = np.arange(n)
    norms = (A ** 2).sum(0)
    for k in range(min(m, n)):
        j = k + int(np.argmax(norms[k:]))
        A[:, [k, j]] = A[:, [j, k]]
        perm[[k, j]] = perm[[j, k]]
        norms[[k, j]] = norms[[j, k]]
        v = A[k:, k].copy()
        nv = np.linalg.norm(v)
        if nv == 0:
            continue
        v[0] += np.sign(v[0] or 1) * nv
        v /= np.linalg.norm(v)
        A[k:, k:] -= 2 * np.outer(v, v @ A[k:, k:])
        norms[k + 1:] = (A[k + 1:, k + 1:] ** 2).sum(0) if k + 1 < m else 0
    return None, A, perm


def nelder_mead(f, x0, scale, iters, rng):
    n = len(x0)
    pts = [x0] + [x0 + scale * rng.standard_normal(n) for _ in range(n)]
    vals = [f(p) for p in pts]
    for it in range(iters):
        order = np.argsort(vals)
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        cen = np.mean(pts[:-1], axis=0)
        xr = cen + (cen - pts[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = cen + 2 * (cen - pts[-1])
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = cen + 0.5 * (pts[-1] - cen)
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                for i in range(1, len(pts)):
                    pts[i] = pts[0] + 0.5 * (pts[i] - pts[0])
                    vals[i] = f(pts[i])
    i = int(np.argmin(vals))
    return pts[i], vals[i]


def evolve(f, x0, sigma, iters, rng, lam=12, log=None, pmap=None):
    """(mu/mu, lambda) evolution strategy with cumulative step-size adaptation (diagonal-free)."""
    pmap = pmap or (lambda fn, xs: [fn(x) for x in xs])
    n = len(x0)
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / (w ** 2).sum()
    cs = (mueff + 2) / (n + mueff + 5)
    ds = 1 + cs + 2 * max(0, np.sqrt((mueff - 1) / (n + 1)) - 1)
    chin = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    ps = np.zeros(n)
    x = x0.copy()
    fx = f(x)
    best = (fx, x.copy())
    for it in range(iters):
        Z = rng.standard_normal((lam, n))
        # Keep the actual samples. Both x and sigma change before we log.
        candidates = [x + sigma * z for z in Z]
        vals = np.array(pmap(f, candidates))
        order = np.argsort(vals)
        zw = w @ Z[order[:mu]]
        x = x + sigma * zw
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * zw
        sigma *= np.exp((cs / ds) * (np.linalg.norm(ps) / chin - 1))
        if vals[order[0]] < best[0]:
            best = (vals[order[0]], candidates[order[0]])
        if log and it % 20 == 0:
            log(it, best[0], sigma, best[1])
    return best[1], best[0]


_ST = {}


def _winit(args):
    element, kmax, cache, face, objective, kref, rule = args
    _ST["st"] = Setup(element, kmax, cache, face_moves=face, objective=objective, kref=kref, rule=rule)


def _wobj(c):
    try:
        v, _ = _ST["st"].evaluate(np.asarray(c))
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        return 1e3
    return float(np.log(v)) if np.isfinite(v) and v > 0 else 1e3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("element")
    ap.add_argument("--kmax", type=int, default=5, help="bubble pool b * P_kmax")
    ap.add_argument("--random", type=int, default=200, help="random admissible choices to sample")
    ap.add_argument("--nm-iters", type=int, default=400)
    ap.add_argument("--restarts", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--es-iters", type=int, default=0)
    ap.add_argument("--face-moves", action="store_true",
                    help="let lift corrections include face functions (changes the face trace space)")
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--init", type=str, help="warm start from the params of an earlier --out file")
    ap.add_argument("--objective", choices=["bloch", "dirichlet", "score", "rate"], default="bloch")
    ap.add_argument("--kref", default="2,3", help="kh values of the score objective")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--lam", type=int, default=12, help="evolution-strategy population")
    ap.add_argument("--rule", type=str, default="",
                    help="F26: stiffness quadrature rule JSON (must be exact on P_{p-1} x DU for every candidate)")
    ap.add_argument("--out", type=str)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "scratch")
    kref = tuple(float(k) for k in a.kref.split(","))
    st = Setup(a.element, a.kmax, cache, face_moves=a.face_moves, objective=a.objective, kref=kref, rule=a.rule or None)
    pool = None
    pmap = None
    if a.workers > 1:
        from multiprocessing import Pool
        pool = Pool(a.workers, initializer=_winit, initargs=((a.element, a.kmax, cache, a.face_moves, a.objective, kref, a.rule or None),))
        pmap = lambda fn, xs: pool.map(_wobj, [list(x) for x in xs])
    print(f"setup {time.time() - t0:.0f}s: n={st.n}, interior={st.nint}, orbits "
          f"{[(n_, s) for n_, s, _ in st.int_orbits]}; rank(P_p + lifts) {st.r0}; irreps interior {st.m_int}, "
          f"forced {st.m_F}; face trace dim {st.face_trace_dim}; lift params {st.nlift} -> {st.Nlift.shape[1]} after {st.nrel} relations; slots "
          f"{[(k, str(nm), A.shape[0]) for k, nm, _, A, _ in st.slots]}; parameters {st.nparams}", flush=True)

    def obj(c):
        try:
            v, why = st.evaluate(c)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return 1e3
        return np.log(v) if np.isfinite(v) and v > 0 else 1e3

    samples = []
    for i in range(a.random):
        c = rng.standard_normal(st.nparams)
        try:
            v, why = st.evaluate(c)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            v = np.inf
        samples.append((v, c))
    fin = sorted([s for s in samples if np.isfinite(s[0])], key=lambda s: s[0])
    print(f"random admissible spaces: {len(fin)}/{a.random} valid; lambda_max*h^2 min {fin[0][0]:.4g}, "
          f"median {fin[len(fin) // 2][0]:.4g}" if fin else "no valid random choice", flush=True)
    best = (fin[0][0], fin[0][1]) if fin else (np.inf, None)
    for r in range(a.restarts):
        x0 = fin[r][1] if r < len(fin) else rng.standard_normal(st.nparams)
        x, fx = nelder_mead(obj, x0, 0.3, a.nm_iters, rng)
        v, _ = st.evaluate(x)
        print(f"restart {r}: lambda_max*h^2 {v:.5g} (lambda1 err {st.last['lambda1_rel_err']:.3e}, "
              f"uni {st.last['uni']:.2e}) {time.time() - t0:.0f}s", flush=True)
        if v < best[0]:
            best = (v, x)
    if a.init:
        x0 = np.array(json.load(open(a.init))["params"])
        v0, _ = st.evaluate(x0)
        print(f"warm start: lambda_max*h^2 {v0:.5g}", flush=True)
        if v0 < best[0]:
            best = (v0, x0)
    if a.es_iters and best[1] is not None:
        def lg(it, fb, sg, xb):
            print(f"  es it {it}: best lambda_max*h^2 {np.exp(fb):.5g}, sigma {sg:.3g}, {time.time() - t0:.0f}s", flush=True)
            if a.out:
                # params depend on the SVD null-space bases of Setup, which LAPACK picks differently for
                # different thread counts; the space rows do not
                Ub = st.space_rows(xb)
                json.dump({"checkpoint": it, "lambda_max_h2": float(np.exp(fb)), "params": list(map(float, xb)),
                           "D": st.D, "space_rows_homog_D": Ub.tolist() if Ub is not None else None,
                           "monomials": st.mons}, open(a.out + ".ckpt", "w"))
        x, fx = evolve(obj, best[1], a.sigma, a.es_iters, rng, lam=a.lam, log=lg, pmap=pmap)
        v, _ = st.evaluate(x)
        if v < best[0]:
            best = (v, x)
    v, x = best
    if x is None:
        return
    st.evaluate(x)
    print(f"best lambda_max*h^2 (N=1) {v:.5g}")
    if a.out:
        U = st.space_rows(x)
        json.dump({"element": a.element, "kmax": a.kmax, "D": st.D, "objective": a.objective, "kref": kref, "rule": a.rule, "lambda_max_h2_N1": v, "params": list(map(float, x)),
                   "space_rows_homog_D": U.tolist(), "monomials": st.mons}, open(a.out, "w"))


if __name__ == "__main__":
    main()

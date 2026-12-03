import sys, numpy as np
sys.path.insert(0, '.')
from fem_test import load_element, reference_matrices, kuhn_mesh
el, N = sys.argv[1], int(sys.argv[2])
e, S, X, W = load_element(el)
Sl = reference_matrices(S, X, W)
# assemble with node-type labels
tets = kuhn_mesh(N); keys = {}; coords = []; kind = []
nz = (np.abs(X) > 1e-12).sum(1)  # 1 vertex, 2 edge, 3 face, 4 interior
dofs_all = []
for T in tets:
    P = X @ T; d = []
    for p, k in zip(P, nz):
        key = tuple(np.round(p * 1e8).astype(np.int64))
        if key not in keys:
            keys[key] = len(coords); coords.append(p); kind.append(k)
        d.append(keys[key])
    dofs_all.append(np.array(d))
coords = np.array(coords); kind = np.array(kind)
inner = np.all((coords > 1e-9) & (coords < 1 - 1e-9), axis=1)
idx = -np.ones(len(coords), int); idx[inner] = np.arange(inner.sum()); n = inner.sum()
K = np.zeros((n, n)); M = np.zeros(n)
for T, d in zip(tets, dofs_all):
    B = (T[1:] - T[0]).T; detB = abs(np.linalg.det(B)); Bi = np.linalg.inv(B); G = Bi @ Bi.T
    Ke = detB * np.einsum('ab,abij->ij', G, Sl); loc = idx[d]; m = loc >= 0; li = loc[m]
    K[np.ix_(li, li)] += Ke[np.ix_(m, m)]; np.add.at(M, li, (detB / 6 * W)[m])
s = 1 / np.sqrt(M); A = K * s[:, None] * s[None, :]
ev, V = np.linalg.eigh(A)
k = kind[inner]
for j in (-1, -2, -3):
    v = V[:, j] ** 2
    share = {t: v[k == t].sum() for t in (1, 2, 3, 4)}
    print(f"eig {ev[j]:.4g}: energy share vertex {share[1]:.2f} edge {share[2]:.2f} face {share[3]:.2f} interior {share[4]:.2f}")
# per node type: min lumped mass / diagonal stiffness ratio
r = np.diag(K) / M
for t in (1, 2, 3, 4):
    if (k == t).any(): print(f"type {t}: max K_ii/M_ii {r[k == t].max():.4g}, min M {M[k == t].min():.3g}")

import json, sys, numpy as np
sys.path.insert(0,'.')
from mlcore import *
from mlsearch import trace_counts, unisolvence
from fem_test import load_element, reference_matrices, assemble
from spacesweep import candidate_partitions
el = sys.argv[1]
e, S0, X, W = load_element(el)
base = []
for D in (6,7): base += candidate_partitions(3,[D],3) + candidate_partitions(3,[D],4)
base += candidate_partitions(3,[8],4)
S1 = Space(3, gens=generators_from_spec(3,5,base))
assert S1.dim == S0.dim, (S1.dim, S0.dim)
def eqkey(S):
    D, rows = invariant_equations(S, 3)
    return D, sorted(tuple(sorted(r.items())) for r in rows)
k0 = eqkey(S1)
def cfl(S):
    Sl = reference_matrices(S, X, W); K, M, _ = assemble(1, X, W, Sl)
    s = 1/np.sqrt(M); ev = np.linalg.eigvalsh(K*s[:,None]*s[None,:]); return ev[-1], abs(ev[0]-3*np.pi**2)/(3*np.pi**2)
print('base', cfl(S1))
cands = candidate_partitions(3,[7,8,9,10],3) + candidate_partitions(3,[7,8,9,10],4)
found = []
for rem in [b for b in base if sum(b) >= 7]:
    for add in cands:
        if add in base: continue
        ext = [b for b in base if b != rem] + [add]
        S = Space(3, gens=generators_from_spec(3,5,ext))
        if S.dim != S0.dim or trace_counts(S) != trace_counts(S1): continue
        if eqkey(S) != k0: continue
        if unisolvence(S, X) < 1e-13: continue
        lm, err = cfl(S)
        print(f"swap {rem}->{add}: lambda_max*h2 {lm:.4g} err {err:.3e}", flush=True)

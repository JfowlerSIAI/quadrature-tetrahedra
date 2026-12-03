import sys, numpy as np
sys.path.insert(0, '.')
from mlcore import *
from mlsearch import *
seed, nstarts, pm = int(sys.argv[1]), int(sys.argv[2]), tuple(int(x) for x in sys.argv[3].split(','))
rng = np.random.default_rng(seed)
S = Space(3, pm=pm) if len(pm) == 4 else Space(2, pm=pm)
d = S.d
c = trace_counts(S)
D, rows = invariant_equations(S, pm[0]-2); eqs = EquationSystem(d, D, rows)
pats, rej, chi, ot = enumerate_patterns(S, c)
for pat in pats:
    orbits = [ot[n] for n, k in pat for _ in range(k)]
    prob = Problem(eqs, orbits)
    vp = VarPro(prob)
    conv = good = 0
    reasons = {}
    for s in range(nstarts):
        t0 = prob.random_start(rng)[:prob.np]
        t, f = lm(vp, t0, iters=1500)
        z = full_from_varpro(prob, t)
        z, f = lm(prob, z, iters=50)
        if f < 1e-24:
            conv += 1
            ok, why = prob.valid(z)
            nodes, W = prob.nodes(z)
            u = unisolvence(S, nodes) if ok else 0
            if ok and u > 1e-10: good += 1
            else: reasons[why or 'uni'] = reasons.get(why or 'uni', 0) + 1
    print(pat, prob.nunk, prob.neq, "converged", conv, "good", good, reasons, flush=True)

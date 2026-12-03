import sys, numpy as np, json
sys.path.insert(0, '.')
from mlcore import *
from mlsearch import *
S = Space(3, pm=(5,5,7,8)); c = trace_counts(S)
D, rows = invariant_equations(S, 3); eqs = EquationSystem(3, D, rows)
pats, rej, chi, ot = enumerate_patterns(S, c)
pat = pats[0]; print(pat)
orbits = [ot[n] for n, k in pat for _ in range(k)]
prob = Problem(eqs, orbits)
rng = np.random.default_rng(int(sys.argv[1]))
conv = 0
for s in range(int(sys.argv[2])):
    z, f = lm(prob, prob.random_start(rng), iters=1500)
    if f < 1e-24:
        conv += 1
        ts, w = prob.split(z)
        bad = [(o.name, list(np.round(o.rep(t), 4))) for o, t in zip(orbits, ts) if o.nparams and not o.check(t)]
        nodes, W = prob.nodes(z)
        print(f"start {s}: minw*n={w.min()*123:.3g} negw={int((w<=0).sum())} badpos={bad} uni={unisolvence(S, nodes):.2g} dmin={min_pair_dist(nodes):.2g}", flush=True)
print("converged", conv)

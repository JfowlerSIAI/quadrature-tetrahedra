import sys, numpy as np
sys.path.insert(0, '.')
from mlcore import *
from mlsearch import *
seed, nstarts, pm = int(sys.argv[1]), int(sys.argv[2]), tuple(int(x) for x in sys.argv[3].split(','))
rng = np.random.default_rng(seed)
# triangle trace solutions
T = Space(2, pm=pm[:3]); Dt, rt = invariant_equations(T, pm[0]-2); et = EquationSystem(2, Dt, rt)
tp, _, _, tot = enumerate_patterns(T, trace_counts(T))
tri = []
for tpat in tp:
    torb = [tot[n] for n, k in tpat for _ in range(k)]
    tprob = Problem(et, torb)
    for s in range(150):
        z, f = lm(tprob, tprob.random_start(rng), iters=800)
        if f < 1e-24 and tprob.valid(z)[0]:
            tri.append((tpat, tprob.split(z)[0]))
print("triangle solutions", len(tri), flush=True)
S = Space(3, pm=pm); c = trace_counts(S)
D, rows = invariant_equations(S, pm[0]-2); eqs = EquationSystem(3, D, rows)
pats, rej, chi, ot = enumerate_patterns(S, c)
mapn = {"V": "V", "E2": "E2", "E": "E", "C": "F3", "I3": "F", "I6": "F6"}
for pat in pats:
    orbits = [ot[n] for n, k in pat for _ in range(k)]
    prob = Problem(eqs, orbits)
    conv = good = 0
    for s in range(nstarts):
        tpat, tts = tri[rng.integers(len(tri))]
        # face/edge params from the triangle solution, by orbit type in order
        pool = {}
        for (n, k), _ in zip([(n, k) for n, k in tpat for _ in range(k)], tts): pass
        tl = []
        for (n, k) in tpat:
            tl.extend([mapn[n]] * k)
        tparams = {}
        for name, t in zip(tl, tts):
            tparams.setdefault(name, []).append(t)
        z = prob.random_start(rng)
        ts, w = prob.split(z)
        used = {}
        zz = []
        for o, t in zip(orbits, ts):
            lst = tparams.get(o.name, [])
            i = used.get(o.name, 0)
            if o.dim_face <= 2 and i < len(lst):
                t = np.array(lst[i]) + rng.normal(0, 1e-3, len(lst[i]))
                used[o.name] = i + 1
            zz.extend(t)
        z = np.concatenate([np.array(zz), w])
        z, f = lm(prob, z, iters=1500)
        if f < 1e-24:
            conv += 1
            ok, why = prob.valid(z)
            nodes, W = prob.nodes(z)
            u = unisolvence(S, nodes) if ok else 0
            ts, w = prob.split(z)
            print(f"  pat {pat} start {s}: valid={ok}{why} uni={u:.2g} minw*n={w.min()*S.dim:.3g}", flush=True)
            if ok and u > 1e-10: good += 1
    print(pat, "converged", conv, "good", good, flush=True)

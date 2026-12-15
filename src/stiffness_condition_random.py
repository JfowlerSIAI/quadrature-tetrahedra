"""F27: Jacobian condition at random starts, monomial basis (first line) and orthonormal basis (second).
  python src/stiffness_condition_random.py ML6n298 1.4.2.11.2
"""
import sys, numpy as np, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, 'src')
import stiffness_homotopy as sh
sh._init(sys.argv[1], '')
K=tuple(int(x) for x in sys.argv[2].split('.'))
orbits=[sh._G['ot'][n] for k,n in zip(K,sh.INTERIOR) for _ in range(k)]
sy=sh.CSystem(sh._G['eqs'],orbits,Crhs=sh._G['Crhs'])
sy0=sh.CSystem(sh._G['eqs'],orbits)
rng=np.random.default_rng(1)
Z0=np.array([sy.random_start(rng) for _ in range(6)])
for S in (sy0, sy):
    F,J=S.eval(Z0)
    print([f"{np.linalg.cond(j):.1e}" for j in J])
    print([f"{s:.1e}" for s in np.linalg.svd(J[0],compute_uv=False)[[0,-5,-3,-2,-1]]])

"""F27: Jacobian condition of the C8 system (orthonormal basis) at a seed rule and under parameter
perturbations.  python src/stiffness_condition.py ML6n298 results/stiffness/atlas/CA-T3-15-209-PI-CH.json
"""
import sys, numpy as np, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, 'src')
import stiffness_homotopy as sh
from stiffness_verify import load_rule
from stiffness_tables import orbit_decomposition
sh._init(sys.argv[1], '')
_,X,W=load_rule(sys.argv[2]); orb=orbit_decomposition(X,W)
orb=sorted(orb,key=lambda o: sh.INTERIOR.index(o[0]))
K=tuple(sum(1 for o in orb if o[0]==n) for n in sh.INTERIOR); print(K)
ot=sh._G['ot']; orbits=[ot[o[0]] for o in orb]
sy=sh.CSystem(sh._G['eqs'],orbits,Crhs=sh._G['Crhs'])
z=np.concatenate([np.concatenate([np.array(o[1],float) for o in orb if ot[o[0]].nparams]), np.array([o[2] for o in orb])*sy.npts])
F,J=sy.eval(z[None]); print('res',np.linalg.norm(F[0]-sy.rhs),'cond',f"{np.linalg.cond(J[0]):.1e}")
rng=np.random.default_rng(0)
for sig in (0.003,0.01,0.03,0.1):
    cs=[]
    for _ in range(5):
        zz=z.copy(); zz[:sy.np]+=sig*rng.standard_normal(sy.np)
        cs.append(np.linalg.cond(sy.eval(zz[None])[1][0]))
    print(sig,[f"{c:.1e}" for c in cs])
from mlsearch import Problem
pr=Problem(sh._G['eqs'],orbits); R,_=pr.residual_jac(sy.to_problem_z(z)); print('orig res',np.linalg.norm(R), 'sumw', sum(o[2]*ot[o[0]].size for o in orb))
print('rhs0', sy.rhs[:3], 'F0', F[0][:3])
from mlsearch import lm
zp,f=lm(pr,sy.to_problem_z(z),iters=200); print('LM f',f, np.abs(zp-sy.to_problem_z(z)).max())
print(orb[:3])

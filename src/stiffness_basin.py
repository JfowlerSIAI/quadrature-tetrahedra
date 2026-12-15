"""F27: LM reconvergence to a seed rule from perturbed parameters, C8 equations in the monomial
basis vs an L2-orthonormal basis (stiffness_homotopy.orthonormal_transform).

  python src/stiffness_basin.py ML6n298 results/stiffness/atlas/CA-T3-15-209-PI-CH.json 0.003,0.01,0.03 10
"""
import sys, copy, numpy as np, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, 'src')
import stiffness_homotopy as sh
from mlsearch import Problem, lm
el, rule = sys.argv[1], sys.argv[2]
sh._init(el, '', rule)
K, z = sh._G['seed_K'], sh._G['seed_z']
ot=sh._G['ot']; orbits=[ot[n] for k,n in zip(K,sh.INTERIOR) for _ in range(k)]
e0=sh._G['eqs']; e1=copy.copy(e0); e1.C, e1.rhs = sh._G['Crhs']
p0, p1 = Problem(e0,orbits), Problem(e1,orbits)
npts=sum(o.size for o in orbits)
zs=np.concatenate([z[:p0.np], z[p0.np:]/npts])
zs,_=lm(p0,zs,iters=100)
rng=np.random.default_rng(5)
for sig in [float(x) for x in sys.argv[3].split(',')]:
    hits=[0,0]
    for trial in range(int(sys.argv[4])):
        zz=zs.copy(); zz[:p0.np]+=sig*rng.standard_normal(p0.np)
        for i,p in enumerate((p0,p1)):
            zf,f=lm(p,zz.copy(),iters=2000)
            R,_=p0.residual_jac(zf)
            if np.linalg.norm(R)<1e-12 and np.abs(zf-zs).max()<1e-6: hits[i]+=1
    print(sig, 'monomial basis', hits[0], 'orthonormal basis', hits[1], 'of', sys.argv[4], flush=True)

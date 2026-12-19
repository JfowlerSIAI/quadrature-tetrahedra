"""F30: degree-4/5 crossover error between ML4n88d-SR + A91 and ML5n129q-R from the measured meshes
(cost_table.curves on the F28/F29 files), under piecewise-linear and 3-point quadratic log-log interpolation.

usage (from src/): crossover_F30.py
"""
import sys, numpy as np
sys.path.insert(0, '.')
from cost_table import curves, cost_at
R='../results/'
f4=[R+x for x in ['cost_ML4n88d_A91S_N246810.json','cost_ML4n88d_A91S_N3579.json','cost_ML4n88d_A91S_N12.json',
   'meshhp_ML4n88dSR_a91_N10.json','meshhp_ML4n88dSR_a91_N12.json','meshhp_ML4n88dSR_a91_N14.json','meshhp_ML4n88dSR_a91_N16.json']]
f5=[R+x for x in ['cost_ML5n129qR_N345.json']+[f'meshhp_ML5n129qR_N{n}.json' for n in (6,7,8,9)]]
cv=curves(f4+f5)
k4=[k for k in cv if 'a91' in k][0]; k5=[k for k in cv if 'rate_n129q' in k][0]
for k in (k4,k5):
    le,lc,N=cv[k]; print(k, N); print('  err', np.exp(le)); print('  cost', np.exp(lc))
for e in (1e-8,3e-9,2e-9,1e-9):
    print(e, cost_at(*cv[k4][:2],e)[0]/1e10, cost_at(*cv[k5][:2],e)[0]/1e10)
# piecewise-linear crossover
def lin(k,x): return np.log(cost_at(*cv[k][:2],np.exp(x))[0])
def quad(k,x):  # 3-point quadratic in log-log through nearest meshes
    le,lc,_=cv[k]; i=np.argsort(abs(le-x))[:3]; return np.polyval(np.polyfit(le[i],lc[i],2),x)
xs=np.linspace(np.log(5e-9),np.log(3e-10),20001)
for nm,f4_,f5_ in [('lin/lin',lin,lin),('quad/quad',quad,quad),('lin4/quad5',lin,quad),('quad4/lin5',quad,lin)]:
    d=np.array([f4_(k4,x)-f5_(k5,x) for x in xs]); j=np.where(np.diff(np.sign(d))!=0)[0]
    print(nm, [f'{np.exp(xs[i]):.3g}' for i in j])

"""Added after the main results were seen (exploratory, logged in the plan): same-predictor comparisons, spread over repeats, curves for the figures."""
import json; from common import *
from joblib import Parallel, delayed
from statsmodels.nonparametric.smoothers_lowess import lowess
O={}
for coh in('main','u50'):
    z=np.load(PRIV/f'oof_{coh}.npz'); y=z['y']; P={k[2:]:z[k] for k in z.files if k.startswith('p_')}; P['tabpfn']=np.load(PRIV/f'oof_tabpfn_{coh}.npz')['p']
    rng=np.random.default_rng(SEED); n=len(y); I=[rng.integers(0,n,n) for _ in range(1000)]; f=lambda m,i:np.mean([auc(y[i],p[i]) for p in P[m]]); bs=lambda m:np.array(Parallel(8)(delayed(f)(m,i) for i in I)); a=np.arange(n)
    B={m:bs(m) for m in('ridge_ext','rf','xgb','tabpfn','simple')}
    O[coh]={'auc_diff_vs_ridge_ext':{m:{'est':float(f(m,a)-f('ridge_ext',a)),'ci':[float(q) for q in np.percentile(B[m]-B['ridge_ext'],[2.5,97.5])]} for m in('rf','xgb','tabpfn')},
            'auc_by_repeat':{m:[float(min(auc(y,p) for p in P[m])),float(max(auc(y,p) for p in P[m]))] for m in P}}
    if coh=='main':
        C={}
        for m in('ridge_core','ridge_smote'):
            q=P[m].mean(0); g=np.linspace(np.quantile(q,.05),np.quantile(q,.95),40); C[m]={'x':g.tolist(),'y':np.clip(lowess(y,q,frac=.75,it=0,xvals=g),0,1).tolist(),'mean_pred':float(P[m].mean())}
        O['calibration_curve']=C
json.dump(O,open(RES/'posthoc.json','w'),indent=1)
print(json.dumps({c:O[c] for c in('main','u50')},indent=0))

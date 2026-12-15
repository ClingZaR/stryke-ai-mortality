"""Metrics with patient-bootstrap intervals from saved out-of-fold predictions -> Results/*.csv, *.json (aggregates only)."""
import json, sys
from common import *
from sklearn.metrics import average_precision_score
from joblib import Parallel, delayed
NB = np.arange(.05,.41,.05)
def one(y,p,h):
    f = p>=h; tp,fp,fn,tn = (f&(y==1)).sum(),(f&(y==0)).sum(),(~f&(y==1)).sum(),(~f&(y==0)).sum(); br = np.mean((p-y)**2); a,b = cal(y,p)
    d = {'auc':auc(y,p),'prauc':average_precision_score(y,p),'brier':br,'scaled_brier':1-br/(y.mean()*(1-y.mean())),'cal_intercept':a,'cal_slope':b,
         'sens':tp/(tp+fn),'spec':tn/(tn+fp),'ppv':tp/max(tp+fp,1),'npv':tn/max(tn+fn,1),'flagged':f.mean()}
    for t in NB: g=p>=t; d[f'nb_{t:.2f}'] = ((g&(y==1)).sum()-(g&(y==0)).sum()*t/(1-t))/len(y)
    return d
def allrep(y,P,H,i): 
    L=[one(y[i],P[r][i],H[r][i]) for r in range(len(P))]; return {k:np.nanmean([x[k] for x in L]) for k in L[0]}
def run(y,M,B=1000):
    rng=np.random.default_rng(SEED); n=len(y); I=[rng.integers(0,n,n) for _ in range(B)]
    I=[i for i in I if 2<=y[i].sum()<n]
    pt={m:allrep(y,*M[m],np.arange(n)) for m in M}
    bs=Parallel(8)(delayed(lambda i:{m:allrep(y,*M[m],i) for m in M})(i) for i in I)
    return pt,bs
ci=lambda v:[float(np.nanpercentile(v,2.5)),float(np.nanpercentile(v,97.5))]
if __name__=='__main__':
    for coh in (sys.argv[1:] or ['main','u50','all']):
        z=np.load(PRIV/f'oof_{coh}.npz'); y=z['y']; M={k[2:]:(z[k],z['h_'+k[2:]]) for k in z.files if k.startswith('p_')}
        if (PRIV/f'oof_tabpfn_{coh}.npz').exists(): t=np.load(PRIV/f'oof_tabpfn_{coh}.npz'); M['tabpfn']=(t['p'],t['h'])
        pt,bs=run(y,M); out={'n':len(y),'deaths':int(y.sum()),'models':{},'auc_diff_vs_ridge_core':{},'brier_diff_vs_ridge_core':{}}
        for m in M:
            out['models'][m]={k:{'est':float(pt[m][k]),'ci':ci([b[m][k] for b in bs])} for k in pt[m]}
            for q in('auc','brier'): out[f'{q}_diff_vs_ridge_core'][m]={'est':float(pt[m][q]-pt['ridge_core'][q]),'ci':ci([b[m][q]-b['ridge_core'][q] for b in bs])}
        pr=y.mean(); out['treat_all_nb']={f'{t:.2f}':float(pr-(1-pr)*t/(1-t)) for t in NB}
        json.dump(out,open(RES/f'performance_{coh}.json','w'),indent=1)
        print(f'\n{coh} n={len(y)} deaths={y.sum()}')
        F=lambda e,d=2:f"{e['est']:.{d}f} ({e['ci'][0]:.{d}f},{e['ci'][1]:.{d}f})"
        for m in M: r=out['models'][m]; print(f"{m:13s} AUC {F(r['auc'])} PR {F(r['prauc'])} Brier {F(r['brier'],3)} slope {F(r['cal_slope'])} int {F(r['cal_intercept'])} sens {F(r['sens'])} spec {F(r['spec'])} ppv {F(r['ppv'])} dAUC {F(out['auc_diff_vs_ridge_core'][m],3)}")

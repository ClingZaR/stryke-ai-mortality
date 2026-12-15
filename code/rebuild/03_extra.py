"""Sample size, missing data, cross-source, subgroups, stability. Aggregates only."""
import json, importlib, warnings; warnings.filterwarnings('ignore')
from common import *
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.model_selection import StratifiedKFold, GridSearchCV
N=importlib.import_module('01_nested_cv'); O={}
X,y,m=cohort('main'); n,E=len(y),int(y.sum()); phi=E/n
# 1 sample size (Riley 2019/2020), assuming a modest model explaining 15% of the maximum R2
mx=1-(phi**phi*(1-phi)**(1-phi))**2; r2=.15*mx; S=.9
O['sample_size']={'prevalence':phi,'max_r2cs':mx,'assumed_r2cs':r2,'by_parameters':{}}
for p in(10,21):
    n1=p/((S-1)*np.log(1-r2/S)); s2=r2/(r2+.05*mx); n2=p/((s2-1)*np.log(1-r2/s2)); n3=(1.96/.05)**2*phi*(1-phi)
    O['sample_size']['by_parameters'][p]={'events_per_parameter':E/p,'n_shrinkage':int(np.ceil(n1)),'n_optimism':int(np.ceil(n2)),'n_overall_risk':int(np.ceil(n3)),'n_needed':int(np.ceil(max(n1,n2,n3))),'events_needed':int(np.ceil(max(n1,n2,n3)*phi))}
def boot(y,P,B=1000):
    rng=np.random.default_rng(SEED); P=np.atleast_2d(P); f=lambda i:np.mean([auc(y[i],p[i]) for p in P]); v=[]
    while len(v)<B:
        i=rng.integers(0,len(y),len(y))
        if 0<y[i].sum()<len(y): v.append(f(i))
    return {'n':len(y),'deaths':int(y.sum()),'auc':float(f(np.arange(len(y)))),'ci':[float(q) for q in np.percentile(v,[2.5,97.5])]}
def cv(X,y,imp=None,R=10):
    P=np.full((R,len(y)),np.nan); _,pipe,g,_,_=N.spec('ridge_core'); pipe=clone(pipe)
    if imp is not None: pipe.set_params(imp=imp)
    def go(r,a,b): return GridSearchCV(pipe,g,scoring='neg_log_loss',cv=StratifiedKFold(5,shuffle=True,random_state=SEED+r)).fit(X[CORE].iloc[a],y[a]).predict_proba(X[CORE].iloc[b])[:,1]
    J=list(N.splits(y,R))
    for (r,k,a,b),p in zip(J,Parallel(8)(delayed(go)(r,a,b) for r,k,a,b in J)): P[r,b]=p
    return P
# 2 missing data
cc=X[CORE].notna().all(axis=1).to_numpy()
O['missing']={'complete_core':boot(y[cc],cv(X[cc].reset_index(drop=True),y[cc])),'chained_equations':boot(y,cv(X,y,IterativeImputer(max_iter=15,random_state=SEED,sample_posterior=False)))}
# 3 across sources
s=m.inraw.to_numpy(); O['across_sources']={}
for lab,a in(('train_excel_test_other',s),('train_other_test_excel',~s)):
    for mod in('simple','ridge_core','xgb'):
        p,h=N.fold(mod,X,y,np.where(a)[0],np.where(~a)[0],SEED); d=boot(y[~a],p); c=cal(y[~a],p); d.update(cal_intercept=float(c[0]),cal_slope=float(c[1]),mean_predicted=float(p.mean()),observed=float(y[~a].mean())); O['across_sources'][f'{lab}_{mod}']=d
# 4 subgroups from main predictions
z=np.load(PRIV/'oof_main.npz'); O['subgroups']={}
ty=np.where(X.ich==1,'ICH',np.where(X.sah==1,'SAH','Ischaemic'))
G={'men':X.male==1,'women':X.male==0,'under 50':X.age<50,'50 and over':X.age>=50,**{t:ty==t for t in('Ischaemic','ICH','SAH')}}
for k,g in G.items():
    g=np.asarray(g); e=int(y[g].sum()); O['subgroups'][k]={mod:boot(y[g],z['p_'+mod][:,g]) for mod in('ridge_core','xgb')} if e>=10 else {'note':'fewer than 10 deaths, not reported'}
# 5 stability
import shap
def st(a,seed):
    g=GridSearchCV(N.spec('ridge_core')[1],N.C,scoring='neg_log_loss',cv=5).fit(X[CORE].iloc[a],y[a]).best_estimator_
    q=N.spec('xgb')[1].set_params(m__max_depth=2,m__n_estimators=100,m__learning_rate=.05).fit(X[EXT].iloc[a],y[a]); v=shap.TreeExplainer(q[-1]).shap_values(q[:-1].transform(X[EXT].iloc[a]))
    return g[-1].coef_[0],np.abs(v).mean(0)
Z=Parallel(8)(delayed(st)(a,r) for r,k,a,b in N.splits(y,10)); co=np.array([q[0] for q in Z]); sh=np.array([q[1] for q in Z]); rk=(-sh).argsort(1).argsort(1)+1
O['stability']={'ridge_coef':{c:{'median':float(np.median(co[:,i])),'range':[float(co[:,i].min()),float(co[:,i].max())],'same_sign':float(max((co[:,i]>0).mean(),(co[:,i]<0).mean()))} for i,c in enumerate(CORE)},
 'xgb_shap_rank':{c:{'median_rank':float(np.median(rk[:,i])),'range':[int(rk[:,i].min()),int(rk[:,i].max())],'top5_share':float((rk[:,i]<=5).mean())} for i,c in enumerate(EXT)}}
json.dump(O,open(RES/'extra.json','w'),indent=1); print(json.dumps(O,indent=0)[:9000])

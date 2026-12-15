"""Reference model fitted on all 398 patients. Saves only the formula (no patient values) and a missing-data table."""
import json, importlib, warnings; warnings.filterwarnings('ignore')
from common import *
from sklearn.model_selection import GridSearchCV, StratifiedKFold
N=importlib.import_module('01_nested_cv'); X,y,_=cohort('main')
g=GridSearchCV(N.spec('ridge_core')[1],N.C,scoring='neg_log_loss',cv=StratifiedKFold(5,shuffle=True,random_state=SEED)).fit(X[CORE],y); b=g.best_estimator_
w,imp,sc,m=b[0],b[1],b[2],b[3]; beta=m.coef_[0]/sc.scale_; a=float(m.intercept_[0]-(m.coef_[0]*sc.mean_/sc.scale_).sum())
r=lambda c,v:round(float(v),0 if c in('age','sbp','dbp') else 2)
D={'penalty_C':float(g.best_params_['m__C']),'intercept':a,'predictors':{c:{'coef':float(beta[i]),'low':r(c,w.lo_[i]),'high':r(c,w.hi_[i]),'median':r(c,imp.statistics_[i])} for i,c in enumerate(CORE)}}
Z=X[CORE].copy()
for c in CORE: q=D['predictors'][c]; Z[c]=Z[c].clip(q['low'],q['high']).fillna(q['median'])
p=1/(1+np.exp(-(a+(Z*[D['predictors'][c]['coef'] for c in CORE]).sum(axis=1)))); D['largest_gap_formula_vs_model']=float(np.abs(p-b.predict_proba(X[CORE])[:,1]).max())
json.dump(D,open(RES/'final_model.json','w'),indent=1); print(json.dumps(D))
M={c:{'missing':float(X[c].isna().mean())} for c in EXT if not c.endswith('_miss') and not c.startswith('ecg')}; M['ecg']={'missing':float(X.ecg_miss.mean())}
json.dump(M,open(RES/'missing.json','w'),indent=1); print({k:round(v['missing'],3) for k,v in M.items()})

S=N.spec('simple')[1].fit(X[['age','ich','sah']],y); w,imp,sc,q=S[0],S[1],S[2],S[3]; be=q.coef_[0]/sc.scale_; a0=float(q.intercept_[0]-(q.coef_[0]*sc.mean_/sc.scale_).sum())
json.dump({'intercept':a0,'predictors':{c:{'coef':float(be[i]),'low':round(float(w.lo_[i]),0),'high':round(float(w.hi_[i]),0)} for i,c in enumerate(['age','ich','sah'])}},open(RES/'final_simple.json','w'),indent=1); print(open(RES/'final_simple.json').read())

"""Repeated nested CV. usage: 01_nested_cv.py cohort [quick]. Saves out-of-fold predictions to Results/private."""
import sys, warnings, time; warnings.filterwarnings('ignore')
from common import *
from joblib import Parallel, delayed
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV, ParameterSampler, RandomizedSearchCV, cross_val_predict
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

class Winsor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        X = np.asarray(X, float); self.lo_, self.hi_ = np.nanquantile(X,.01,axis=0), np.nanquantile(X,.99,axis=0); return self
    def transform(self, X): return np.clip(np.asarray(X, float), self.lo_, self.hi_)

pre = lambda: [('w',Winsor()),('imp',SimpleImputer(strategy='median',keep_empty_features=True)),('sc',StandardScaler())]
C = {'m__C': np.logspace(-3,1.5,10)}
RF = {'m__max_depth':[2,3,5,8,None],'m__min_samples_leaf':[3,5,10,20],'m__max_features':['sqrt',.3,.6]}
XG = {'m__max_depth':[1,2,3],'m__learning_rate':[.02,.05,.1],'m__n_estimators':[50,100,200,300],'m__min_child_weight':[1,5,10],'m__subsample':[.6,.8],'m__colsample_bytree':[.5,.8],'m__reg_lambda':[1,5,20]}
def spec(name):
    """-> columns, pipeline, grid, n_iter (0=grid), calibrate"""
    lr = lambda cw=None: LogisticRegression(max_iter=3000, class_weight=cw)
    rf = lambda cw=None: RandomForestClassifier(300, class_weight=cw, random_state=SEED, n_jobs=1)
    sm = [('s',SMOTE(random_state=SEED,k_neighbors=5))]
    return {'simple':(['age','ich','sah'],Pipeline(pre()+[('m',LogisticRegression(C=1e6,max_iter=3000))]),None,0,False),
     'ridge_core':(CORE,Pipeline(pre()+[('m',lr())]),C,0,False),'ridge_ext':(EXT,Pipeline(pre()+[('m',lr())]),C,0,False),
     'rf':(EXT,Pipeline(pre()+[('m',rf())]),RF,15,True),
     'xgb':(EXT,Pipeline(pre()+[('m',XGBClassifier(eval_metric='logloss',random_state=SEED,n_jobs=1))]),XG,20,True),
     'ridge_weight':(CORE,Pipeline(pre()+[('m',lr('balanced'))]),C,0,False),'ridge_smote':(CORE,ImbPipeline(pre()+sm+[('m',lr())]),C,0,False),
     'rf_none':(EXT,Pipeline(pre()+[('m',rf())]),RF,15,False),'rf_weight':(EXT,Pipeline(pre()+[('m',rf('balanced'))]),RF,15,False),
     'rf_smote':(EXT,ImbPipeline(pre()+sm+[('m',rf())]),RF,15,False)}[name]
lg = lambda p: np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4))).reshape(-1,1)
def threshold(y, p, sens=.8):
    s = np.sort(p[y==1])[::-1]; return s[int(np.ceil(sens*len(s)))-1]

def fold(name, X, y, tr, te, seed):
    if name == 'prevalence': return np.full(len(te), y[tr].mean()), y[tr].mean()
    cols, pipe, grid, it, calib = spec(name); A, B = X[cols].iloc[tr], X[cols].iloc[te]
    inner = StratifiedKFold(5, shuffle=True, random_state=seed)
    if grid is None: best = clone(pipe)
    else:
        s = GridSearchCV(pipe,grid,scoring='neg_log_loss',cv=inner,refit=False) if not it else RandomizedSearchCV(pipe,grid,n_iter=it,scoring='neg_log_loss',cv=inner,refit=False,random_state=seed)
        best = clone(pipe).set_params(**s.fit(A,y[tr]).best_params_)
    oof = cross_val_predict(best,A,y[tr],cv=StratifiedKFold(5,shuffle=True,random_state=seed+1),method='predict_proba')[:,1]
    p = best.fit(A,y[tr]).predict_proba(B)[:,1]
    if calib:
        c = LogisticRegression(C=1e6).fit(lg(oof),y[tr]); oof, p = c.predict_proba(lg(oof))[:,1], c.predict_proba(lg(p))[:,1]
    return p, threshold(y[tr], oof)

def splits(y, R):
    for r in range(R):
        for k,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=SEED+r).split(y,y)): yield r,k,a,b

if __name__ == '__main__':
    coh = sys.argv[1]; R = 1 if 'quick' in sys.argv else 10; X,y,_ = cohort(coh); t0 = time.time()
    names = ['prevalence','simple','ridge_core','ridge_ext','rf','xgb'] + (['ridge_weight','ridge_smote','rf_none','rf_weight','rf_smote'] if coh=='main' else [])
    jobs = [(n,r,k,a,b) for n in names for r,k,a,b in splits(y,R)]
    out = Parallel(8,batch_size=1)(delayed(fold)(n,X,y,a,b,SEED+100*r+k) for n,r,k,a,b in jobs)
    P = {n:np.full((R,len(y)),np.nan) for n in names}; H = {n:np.full((R,len(y)),np.nan) for n in names}
    for (n,r,k,a,b),(p,h) in zip(jobs,out): P[n][r,b] = p; H[n][r,b] = h
    PRIV.mkdir(exist_ok=True,parents=True)
    if R > 1: np.savez(PRIV/f'oof_{coh}.npz', y=y, **{f'p_{n}':v for n,v in P.items()}, **{f'h_{n}':v for n,v in H.items()})
    print(coh, len(y), int(y.sum()), f'{time.time()-t0:.0f}s')
    if R == 1: print('quick timing only, no scores shown')

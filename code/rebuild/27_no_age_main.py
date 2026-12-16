"""Main analysis without age (the recorded ages disagree with the source study). Plan written first (14 Dec 2026).
usage: 27_no_age_main.py run COHORT [models] | tabpfn COHORT | report COHORT | quick
Out-of-fold predictions -> Results/private/oof_noage_<cohort>.npz; aggregates -> Results/noage_<cohort>.json"""
import os, sys, json, time, importlib, warnings; warnings.filterwarnings('ignore')
from common import *
from joblib import Parallel, delayed
from scipy.stats import t as T
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
N = importlib.import_module('01_nested_cv'); ci = lambda v: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]
EXT_NA = [c for c in EXT if c != 'age']; PLUS = EXT_NA+['af', 'prev_tia', 'bmi', 'bmi_miss']; DER = CORE_NA+['pp']

class Firth(BaseEstimator, ClassifierMixin):
    """Firth's penalised logistic regression with the intercept re-estimated afterwards (FLIC, Puhr et al. 2017)."""
    def fit(self, X, y):
        X = np.asarray(X, float); Z = np.c_[np.ones(len(X)), X]; b = np.zeros(Z.shape[1]); y = np.asarray(y, float)
        for _ in range(100):
            p = 1/(1+np.exp(-np.clip(Z@b, -30, 30))); W = p*(1-p); I = (Z*W[:, None]).T@Z; Ii = np.linalg.pinv(I)
            h = np.einsum('ij,jk,ik->i', Z*np.sqrt(W)[:, None], Ii, Z*np.sqrt(W)[:, None]); s = Ii@(Z.T@(y-p+h*(.5-p)))
            st = np.max(np.abs(s)); s = s if st <= 5 else s*5/st; b = b+s
            if np.abs(s).max() < 1e-8: break
        lp = X@b[1:]; a = b[0]
        for _ in range(100):                                    # FLIC: refit the intercept with the slopes fixed
            p = 1/(1+np.exp(-np.clip(a+lp, -30, 30))); g = (y-p).sum(); a += g/max((p*(1-p)).sum(), 1e-9)
            if abs(g) < 1e-9: break
        self.coef_, self.intercept_, self.classes_ = b[1:], a, np.array([0, 1]); return self
    def predict_proba(self, X):
        p = 1/(1+np.exp(-np.clip(np.asarray(X, float)@self.coef_+self.intercept_, -30, 30))); return np.c_[1-p, p]
    def predict(self, X): return (self.predict_proba(X)[:, 1] >= .5).astype(int)

class Inter(BaseEstimator, TransformerMixin):
    """Appends products of each haemorrhage type with glucose and with systolic pressure (after imputation and scaling)."""
    def __init__(self, cols=None): self.cols = cols
    def fit(self, X, y=None): return self
    def transform(self, X):
        X = np.asarray(X, float); c = self.cols; i = {k: c.index(k) for k in ('ich', 'sah', 'glucose', 'sbp')}
        return np.c_[X, X[:, i['ich']]*X[:, i['glucose']], X[:, i['sah']]*X[:, i['glucose']], X[:, i['ich']]*X[:, i['sbp']], X[:, i['sah']]*X[:, i['sbp']]]

def spec(name):
    from catboost import CatBoostClassifier
    lr = lambda: LogisticRegression(max_iter=3000); P = lambda m: Pipeline(N.pre()+[('m', m)])
    rf = lambda: RandomForestClassifier(300, random_state=SEED, n_jobs=1); xg = lambda: XGBClassifier(eval_metric='logloss', random_state=SEED, n_jobs=1)
    cb = lambda: CatBoostClassifier(verbose=0, random_seed=SEED, thread_count=1, allow_writing_files=False)
    CBG = {'m__depth': [2, 3, 4, 6], 'm__learning_rate': [.02, .05, .1], 'm__iterations': [100, 200, 400], 'm__l2_leaf_reg': [1, 3, 10, 30]}
    S = {'type': (['ich', 'sah'], P(LogisticRegression(C=1e6, max_iter=3000)), None, 0, False),
         'ridge_core': (CORE_NA, P(lr()), N.C, 0, False), 'ridge_ext': (EXT_NA, P(lr()), N.C, 0, False), 'ridge_plus': (PLUS, P(lr()), N.C, 0, False),
         'ridge_derived': (DER, Pipeline(N.pre()+[('x', Inter(DER)), ('m', lr())]), N.C, 0, False),
         'firth_core': (CORE_NA, P(Firth()), None, 0, False)}
    for s, cols in (('core', CORE_NA), ('ext', EXT_NA), ('plus', PLUS)):
        S[f'rf_{s}'] = (cols, P(rf()), N.RF, 15, True); S[f'xgb_{s}'] = (cols, P(xg()), N.XG, 20, True)
    from imblearn.pipeline import Pipeline as IP; from imblearn.over_sampling import SMOTE
    sm = [('s', SMOTE(random_state=SEED, k_neighbors=5))]
    S['ridge_core_smote'] = (CORE_NA, IP(N.pre()+sm+[('m', lr())]), N.C, 0, False); S['ridge_core_weight'] = (CORE_NA, P(LogisticRegression(max_iter=3000, class_weight='balanced')), N.C, 0, False)
    S['rf_ext_none'] = (EXT_NA, P(rf()), N.RF, 15, False); S['rf_ext_smote'] = (EXT_NA, IP(N.pre()+sm+[('m', rf())]), N.RF, 15, False)
    for s, cols in (('ext', EXT_NA), ('plus', PLUS)): S[f'catboost_{s}'] = (cols, P(cb()), CBG, 15, True)
    return S[name]
MODELS = ['type', 'ridge_core', 'ridge_ext', 'ridge_plus', 'ridge_derived', 'firth_core', 'rf_core', 'xgb_core', 'rf_ext', 'xgb_ext', 'catboost_ext', 'rf_plus', 'xgb_plus', 'catboost_plus']
RESAMP = ['ridge_core_smote', 'ridge_core_weight', 'rf_ext_none', 'rf_ext_smote']
SENS = ['type', 'ridge_core', 'ridge_ext', 'rf_ext', 'xgb_ext']
def go(n, X, y, a, b, seed): N.spec = spec; return N.fold(n, X, y, a, b, seed)

def tabpfn(coh):
    os.environ['TABPFN_DISABLE_TELEMETRY'] = '1'; os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'; os.environ['DO_NOT_TRACK'] = '1'
    from tabpfn import TabPFNClassifier; from tabpfn.constants import ModelVersion
    import socket
    def _blocked(*a, **k): raise OSError('network blocked while hospital data is loaded')
    socket.socket.connect = _blocked; socket.socket.connect_ex = _blocked; socket.create_connection = _blocked
    mk = lambda s: TabPFNClassifier.create_default_for_version(ModelVersion.V2, device='cuda', random_state=s)
    X, y, _ = cohort(coh); out = {}
    for nm, cols in (('tabpfn_ext', EXT_NA), ('tabpfn_plus', PLUS)):
        A = X[cols].to_numpy(float); P = np.full((10, len(y)), np.nan); H = P.copy()
        for r, k, a, b in N.splits(y, 10):
            s = SEED+100*r+k; oof = np.zeros(len(a))
            for i, j in StratifiedKFold(5, shuffle=True, random_state=s).split(a, y[a]): oof[j] = mk(s).fit(A[a[i]], y[a[i]]).predict_proba(A[a[j]])[:, 1]
            P[r, b] = mk(s).fit(A[a], y[a]).predict_proba(A[b])[:, 1]; H[r, b] = N.threshold(y[a], oof)
        out[f'p_{nm}'] = P; out[f'h_{nm}'] = H; print(nm, 'done', flush=True)
    np.savez(PRIV/f'oof_noage_tabpfn_{coh}.npz', **out)

def tabicl(coh):
    os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    from tabicl import TabICLClassifier
    import socket
    def _blocked(*a, **k): raise OSError('network blocked while hospital data is loaded')
    socket.socket.connect = _blocked; socket.socket.connect_ex = _blocked; socket.create_connection = _blocked
    X, y, _ = cohort(coh); out = {}
    for nm, cols in (('tabicl_ext', EXT_NA), ('tabicl_plus', PLUS)):
        A = X[cols].to_numpy(float); P = np.full((10, len(y)), np.nan); H = P.copy()
        for r, k, a, b in N.splits(y, 10):
            s = SEED+100*r+k; oof = np.zeros(len(a)); mk = lambda: TabICLClassifier(random_state=s)
            for i, j in StratifiedKFold(5, shuffle=True, random_state=s).split(a, y[a]): oof[j] = mk().fit(A[a[i]], y[a[i]]).predict_proba(A[a[j]])[:, 1]
            P[r, b] = mk().fit(A[a], y[a]).predict_proba(A[b])[:, 1]; H[r, b] = N.threshold(y[a], oof)
        out[f'p_{nm}'] = P; out[f'h_{nm}'] = H; print(nm, 'done', flush=True)
    np.savez(PRIV/f'oof_noage_tabicl_{coh}.npz', **out)

def report(coh, B=1000):
    X, y, m = cohort(coh); n = len(y); S = list(N.splits(y, 10)); z = np.load(PRIV/f'oof_noage_{coh}.npz')
    P = {k[2:]: z[k] for k in z.files if k.startswith('p_')}; Hh = {k[2:]: z[k] for k in z.files if k.startswith('h_')}
    for extra in ('tabpfn', 'tabicl', 'resamp'):
      if (PRIV/f'oof_noage_{extra}_{coh}.npz').exists():
        t = np.load(PRIV/f'oof_noage_{extra}_{coh}.npz'); P.update({k[2:]: t[k] for k in t.files if k.startswith('p_')}); Hh.update({k[2:]: t[k] for k in t.files if k.startswith('h_')})
    prev = np.array([[y[a].mean()]*1 for _, _, a, _ in S]); PR = np.full((10, n), np.nan)
    for (r, k, a, b) in S: PR[r, b] = y[a].mean()
    names = list(P); g = np.random.default_rng(SEED); I = [i for i in (g.integers(0, n, n) for _ in range(B)) if 2 <= y[i].sum() < n]
    ll = lambda yy, p: -np.mean(yy*np.log(np.clip(p, 1e-6, 1))+(1-yy)*np.log(np.clip(1-p, 1e-6, 1)))
    def st(i):
        o = {}
        for k in names:
            p = P[k][:, i]; yy = y[i]; c = [cal(yy, p[r]) for r in range(10)]
            o[k] = {'auc': np.mean([auc(yy, p[r]) for r in range(10)]), 'brier': np.mean((p-yy)**2), 'brier_gain': np.mean((PR[:, i]-yy)**2)-np.mean((p-yy)**2),
                    'll_gain': np.mean([ll(yy, PR[r, i])-ll(yy, p[r]) for r in range(10)]), 'cal_slope': np.nanmean([x[1] for x in c]), 'cal_intercept': np.nanmean([x[0] for x in c]),
                    'flagged': np.mean([np.mean(p[r] >= Hh[k][r, i]) for r in range(10)]), 'ppv': np.mean([yy[p[r] >= Hh[k][r, i]].mean() if (p[r] >= Hh[k][r, i]).any() else np.nan for r in range(10)])}
        return o
    pt = st(np.arange(n)); bs = Parallel(8)(delayed(st)(i) for i in I)
    O = {'n': n, 'deaths': int(y.sum()), 'observed': float(y.mean()), 'models': {k: {q: {'est': float(pt[k][q]), 'ci': ci([b[k][q] for b in bs])} for q in pt[k]} for k in names}}
    ref = 'ridge_core'; others = [k for k in names if k != ref]
    D = np.array([[b[k]['auc']-b[ref]['auc'] for k in others] for b in bs]); d0 = np.array([pt[k]['auc']-pt[ref]['auc'] for k in others]); se = D.std(0, ddof=1)
    cmax = float(np.percentile(np.max(np.abs(D-d0)/se, 1), 95)); cor = np.sqrt(1/50+np.mean([len(b)/len(a) for _, _, a, b in S])); q = T.ppf(.975, 49)
    O['simultaneous_factor'] = cmax; O['n_comparisons'] = len(others); O['gain'] = {}
    for j, k in enumerate(others):
        dd = np.array([auc(y[b], P[k][r, b])-auc(y[b], P[ref][r, b]) for r, _, _, b in S]); h = q*dd.std(ddof=1)*cor
        O['gain'][k] = {'bootstrap': {'est': float(d0[j]), 'ci': ci(D[:, j])}, 'simultaneous': {'est': float(d0[j]), 'ci': [float(d0[j]-cmax*se[j]), float(d0[j]+cmax*se[j])]},
                        'refit': {'est': float(dd.mean()), 'ci': [float(dd.mean()-h), float(dd.mean()+h)]},
                        'better': bool(d0[j]-cmax*se[j] > 0 and O['models'][k]['brier_gain']['ci'][0] > 0)}
    for k in names:   # gain over stroke type alone
        if k == 'type': continue
        O['gain'].setdefault('v_type', {})[k] = {'est': float(pt[k]['auc']-pt['type']['auc']), 'ci': ci([b[k]['auc']-b['type']['auc'] for b in bs])}
    pr = y.mean(); O['treat_all_nb_10'] = float(pr-(1-pr)*.1/.9)
    json.dump(O, open(RES/f'noage_{coh}.json', 'w'), indent=1)
    for k in names: r = O['models'][k]; print(f"{k:15s} AUC {r['auc']['est']:.3f} ({r['auc']['ci'][0]:.3f},{r['auc']['ci'][1]:.3f}) brier_gain {r['brier_gain']['est']:.4f} ({r['brier_gain']['ci'][0]:.4f},{r['brier_gain']['ci'][1]:.4f}) slope {r['cal_slope']['est']:.2f}", ('' if k == ref else f"gain {O['gain'][k]['bootstrap']['est']:.3f} sim ({O['gain'][k]['simultaneous']['ci'][0]:.3f},{O['gain'][k]['simultaneous']['ci'][1]:.3f}) refit ({O['gain'][k]['refit']['ci'][0]:.3f},{O['gain'][k]['refit']['ci'][1]:.3f}) better={O['gain'][k]['better']}"))

if __name__ == '__main__':
    mode = sys.argv[1]; t0 = time.time()
    if mode == 'quick':
        X, y, _ = cohort('source'); r, k, a, b = next(N.splits(y, 1))
        for nm in MODELS: t = time.time(); p, h = go(nm, X, y, a, b, SEED); print(nm, np.isfinite(p).all(), f'{time.time()-t:.1f}s', flush=True)
        sys.exit()
    coh = sys.argv[2]
    if mode == 'run':
        X, y, _ = cohort(coh); names = RESAMP if len(sys.argv) > 3 and sys.argv[3] == 'resamp' else (MODELS if coh == 'source' else SENS)
        J = [(nm, r, k, a, b) for nm in names for r, k, a, b in N.splits(y, 10)]
        R = Parallel(8, batch_size=1)(delayed(go)(nm, X, y, a, b, SEED+100*r+k) for nm, r, k, a, b in J)
        P = {nm: np.full((10, len(y)), np.nan) for nm in names}; H = {nm: np.full((10, len(y)), np.nan) for nm in names}
        for (nm, r, k, a, b), (p, h) in zip(J, R): P[nm][r, b] = p; H[nm][r, b] = h
        np.savez(PRIV/(f'oof_noage_resamp_{coh}.npz' if names == RESAMP else f'oof_noage_{coh}.npz'), y=y, **{f'p_{k}': v for k, v in P.items()}, **{f'h_{k}': v for k, v in H.items()}); print(coh, 'saved', f'{time.time()-t0:.0f}s')
    if mode == 'tabpfn': tabpfn(coh)
    if mode == 'tabicl': tabicl(coh)
    if mode == 'report': report(coh)

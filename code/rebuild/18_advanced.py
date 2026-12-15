"""Wider benchmark, listed in the plan before it was run. usage: 18_advanced.py cohort [quick]. Aggregates only, in Results/advanced_<cohort>.json."""
import sys, json, time, importlib, warnings; warnings.filterwarnings('ignore')
from common import *
from joblib import Parallel, delayed
from scipy.stats import t as T
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from imblearn.ensemble import BalancedRandomForestClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
N = importlib.import_module('01_nested_cv'); pre, lg = N.pre, N.lg
XB = lambda **k: XGBClassifier(eval_metric='logloss', random_state=SEED, n_jobs=1, **k)
WIDE = {'m__max_depth': [1, 2, 3, 4, 6], 'm__learning_rate': [.01, .02, .05, .1, .2], 'm__n_estimators': [50, 100, 200, 300, 500], 'm__min_child_weight': [1, 3, 5, 10, 20], 'm__subsample': [.5, .7, .9], 'm__colsample_bytree': [.3, .5, .8], 'm__reg_lambda': [.1, 1, 5, 20, 50], 'm__reg_alpha': [0, .1, 1, 5], 'm__gamma': [0, .5, 2]}
UP = ('age', 'glucose', 'inr', 'troponin')
def spec(n):
    """columns, pipeline, grid, draws, calibrate"""
    P = lambda m, *mid: Pipeline(pre()+list(mid)+[('m', m)])
    return {'enet': (EXT, P(LogisticRegression(solver='saga', l1_ratio=.5, max_iter=4000)), {'m__C': np.logspace(-2.5, 1, 12), 'm__l1_ratio': [.1, .3, .5, .7, .9, 1]}, 25, False),
     'ridge_inter': (CORE, P(LogisticRegression(max_iter=4000), ('poly', PolynomialFeatures(2, interaction_only=True, include_bias=False)), ('sc2', StandardScaler())), {'m__C': np.logspace(-5, 0, 11)}, 11, False),
     'svm': (EXT, P(SVC(probability=False, random_state=SEED)), {'m__C': np.logspace(-2, 2, 9), 'm__gamma': np.logspace(-3.5, -.5, 7)}, 25, True),
     'catboost': (EXT, P(CatBoostClassifier(verbose=0, random_seed=SEED, thread_count=1, allow_writing_files=False)), {'m__depth': [2, 3, 4, 6], 'm__learning_rate': [.02, .05, .1], 'm__iterations': [100, 200, 400], 'm__l2_leaf_reg': [1, 3, 10, 30]}, 12, True),
     'xgb_wide': (EXT, P(XB()), WIDE, 80, True),
     'xgb_mono': (EXT, P(XB(monotone_constraints=tuple(int(c in UP) for c in EXT))), N.XG, 20, True),
     'rf_balanced': (EXT, P(BalancedRandomForestClassifier(300, sampling_strategy='all', replacement=True, bootstrap=False, random_state=SEED, n_jobs=1)), N.RF, 15, True),
     'xgb_weight': (EXT, P(XB(scale_pos_weight=7)), N.XG, 20, True),
     'stack': (EXT, StackingClassifier([('ridge', P(LogisticRegression(C=.03, max_iter=3000))), ('rf', P(RandomForestClassifier(300, max_depth=5, min_samples_leaf=5, random_state=SEED, n_jobs=1))), ('xgb', P(XB(max_depth=2, learning_rate=.05, n_estimators=100, min_child_weight=5, subsample=.8, colsample_bytree=.5, reg_lambda=5)))], LogisticRegression(C=1, max_iter=3000), cv=StratifiedKFold(5, shuffle=True, random_state=SEED), stack_method='predict_proba', n_jobs=1), None, 0, False),
     'rf': N.spec('rf'), 'xgb': N.spec('xgb')}[n]
def calib(kind, o, yt, p):
    if kind == 'none': return p
    if kind == 'sigmoid': return LogisticRegression(C=1e6).fit(lg(o), yt).predict_proba(lg(p))[:, 1]
    if kind == 'isotonic': return IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip').fit(o, yt).predict(p)
    f = lambda v: np.c_[np.log(np.clip(v, 1e-4, 1-1e-4)), -np.log(1-np.clip(v, 1e-4, 1-1e-4))]; return LogisticRegression(C=1e6, max_iter=2000).fit(f(o), yt).predict_proba(f(p))[:, 1]
def fold(n, X, y, tr, te, seed):
    cols, pipe, grid, it, cal_ = spec(n); A, B = X[cols].iloc[tr], X[cols].iloc[te]; inner = StratifiedKFold(5, shuffle=True, random_state=seed); m = clone(pipe)
    if grid: m.set_params(**RandomizedSearchCV(pipe, grid, n_iter=it, scoring='roc_auc' if n == 'svm' else 'neg_log_loss', cv=inner, refit=False, random_state=seed).fit(A, y[tr]).best_params_)
    me = 'decision_function' if n == 'svm' else 'predict_proba'; g = (lambda v: v) if n == 'svm' else (lambda v: v[:, 1]); m.fit(A, y[tr]); p = g(getattr(m, me)(B))
    if not cal_: return {'none': p}
    o = g(cross_val_predict(m, A, y[tr], cv=StratifiedKFold(5, shuffle=True, random_state=seed+1), method=me))
    if n == 'svm': c = LogisticRegression(C=1e6).fit(o.reshape(-1, 1), y[tr]); return {'sigmoid': c.predict_proba(p.reshape(-1, 1))[:, 1]}
    return {k: calib(k, o, y[tr], p) for k in (('none', 'sigmoid', 'isotonic', 'beta') if n in ('rf', 'xgb', 'catboost') else ('sigmoid',))}
NAMES = ['enet', 'ridge_inter', 'svm', 'catboost', 'xgb_wide', 'xgb_mono', 'rf_balanced', 'xgb_weight', 'stack', 'rf', 'xgb']
if __name__ == '__main__':
    c = sys.argv[1]; R = 1 if 'quick' in sys.argv else 10; X, y, _ = cohort(c); S = list(N.splits(y, R)); t0 = time.time(); J = [(n, *s) for n in NAMES for s in S]
    if R == 1:
        for n in NAMES: t = time.time(); z = fold(n, X, y, S[0][2], S[0][3], SEED); print(n, f'{time.time()-t:.1f}s', all(np.isfinite(v).all() for v in z.values()), flush=True)
        sys.exit()
    out = Parallel(8, batch_size=1)(delayed(fold)(n, X, y, a, b, SEED+100*r+k) for n, r, k, a, b in J); P = {}
    for (n, r, k, a, b), d in zip(J, out):
        for q, p in d.items(): P.setdefault(f'{n}|{q}', np.full((R, len(y)), np.nan))[r, b] = p
    z = np.load(PRIV/f'oof_{c}.npz'); Q = {k: z['p_'+k] for k in ('simple', 'ridge_core', 'ridge_ext', 'rf', 'xgb')}; Q['tabpfn'] = np.load(PRIV/f'oof_tabpfn_{c}.npz')['p']
    L = lambda p: np.log(np.clip(p, 1e-4, 1-1e-4)/(1-np.clip(p, 1e-4, 1-1e-4))); P['average|none'] = 1/(1+np.exp(-np.mean([L(Q[k]) for k in ('ridge_ext', 'rf', 'xgb', 'tabpfn')], 0))); P['reference'] = Q['ridge_core']; P['simple'] = Q['simple']
    np.savez(PRIV/f'oof_advanced_{c}.npz', **P)
    g = np.random.default_rng(SEED); n = len(y); I = [g.integers(0, n, n) for _ in range(1000)]; I = [i for i in I if y[i].sum() >= 2]; ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    A = lambda M, i: np.mean([auc(y[i], p[i]) for p in M]); B = {k: np.array(Parallel(8)(delayed(A)(M, i) for i in I)) for k, M in P.items()}; cor = np.sqrt(1/len(S)+np.mean([len(b)/len(a) for _, _, a, b in S])); q = T.ppf(.975, len(S)-1); O = {}
    W = {k: np.array([auc(y[b], M[r, b]) for r, _, _, b in S]) for k, M in P.items()}; av = (y-y.mean())**2
    for k, M in P.items():
        e = (M-y)**2; cc = [cal(y, p) for p in M]; d = W[k]-W['reference']; h = q*d.std(ddof=1)*cor
        O[k] = {'auc': {'est': float(A(M, np.arange(n))), 'ci': ci(B[k])}, 'brier': float(e.mean()), 'log_loss': float(np.mean([log_loss(y, np.clip(p, 1e-4, 1-1e-4)) for p in M])), 'brier_gain_v_average': {'est': float(av.mean()-e.mean()), 'ci': ci([((y[i]-y[i].mean())**2).mean()-e[:, i].mean() for i in I])},
                'cal_intercept': float(np.mean([x[0] for x in cc])), 'cal_slope': float(np.mean([x[1] for x in cc])), 'gain': {'est': float(A(M, np.arange(n))-A(P['reference'], np.arange(n))), 'ci': ci(B[k]-B['reference'])}, 'gain_refit': {'est': float(d.mean()), 'ci': [float(d.mean()-h), float(d.mean()+h)]}}
    json.dump({'n': n, 'deaths': int(y.sum()), 'models': O}, open(RES/f'advanced_{c}.json', 'w'), indent=1); f = lambda v: f"{v['est']:.3f} ({v['ci'][0]:.3f} to {v['ci'][1]:.3f})"
    print(c, f'{time.time()-t0:.0f}s'); [print(f"{k:22} {f(v['auc'])} brier {v['brier']:.4f} ll {v['log_loss']:.3f} slope {v['cal_slope']:.2f} gain {f(v['gain'])} refit {f(v['gain_refit'])} v avg {f(v['brier_gain_v_average'])}") for k, v in O.items()]

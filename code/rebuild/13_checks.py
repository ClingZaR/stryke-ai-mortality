"""Checks added after the main results were seen. usage: 13_checks.py run | report. Aggregates only in Results/checks.json."""
import sys, json, importlib, warnings; warnings.filterwarnings('ignore')
from common import *
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from scipy.stats import t as T
N = importlib.import_module('01_nested_cv'); base = N.spec
CONT = [0, 2, 3, 4, 5]                      # age, systolic, diastolic, glucose, INR within CORE
LATE = ['sbp', 'dbp', 'inr']                # time of measurement not stated in the source

class RCS(BaseEstimator, TransformerMixin):
    """Restricted cubic spline, 3 knots (10th, 50th, 90th percentile): adds one curved term per continuous predictor."""
    def fit(self, X, y=None): self.k_ = np.percentile(X[:, CONT], [10, 50, 90], axis=0); return self
    def transform(self, X):
        Z = []
        for j, c in enumerate(CONT):
            a, b, d = self.k_[:, j]; p = lambda q: np.clip(X[:, c]-q, 0, None)**3
            Z.append((p(a)-p(b)*(d-a)/max(d-b, 1e-6)+p(d)*(b-a)/max(d-b, 1e-6))/max(d-a, 1e-6)**2)
        return np.c_[X, np.array(Z).T]

def spec(name):
    if name == 'ridge_spline':
        p = N.pre(); return CORE, Pipeline([p[0], p[1], ('rcs', RCS()), p[2], ('m', LogisticRegression(max_iter=3000))]), N.C, 0, False
    if name.endswith('_notime'):
        c, *r = base(name[:-7]); return ([x for x in c if x not in LATE], *r)
    if name == 'ridge_smote_cal': c, p, g, i, _ = base('ridge_smote'); return c, p, g, i, True
    return base(name)
N.spec = spec

def mi_fold(X, y, tr, te, seed, m=10):
    """Proper multiple imputation inside the training fold; predictions averaged over imputations."""
    P = []
    for j in range(m):
        imp = IterativeImputer(max_iter=10, sample_posterior=True, random_state=seed*100+j).fit(X[CORE].iloc[tr]); A, B = imp.transform(X[CORE].iloc[tr]), imp.transform(X[CORE].iloc[te])
        g = GridSearchCV(N.spec('ridge_core')[1], N.C, scoring='neg_log_loss', cv=StratifiedKFold(5, shuffle=True, random_state=seed)).fit(A, y[tr]); P.append(g.predict_proba(B)[:, 1])
    return np.mean(P, 0), np.nan

def job(c, n, tr, te, seed):
    N.spec = spec; X, y, _ = DATA[c]
    return mi_fold(X, y, tr, te, seed) if n == 'ridge_mi' else N.fold(n, X, y, tr, te, seed)

PLAN = {'main': ['ridge_spline', 'ridge_core_notime', 'rf_notime', 'xgb_notime', 'ridge_smote_cal', 'ridge_mi'], 'u50': ['ridge_spline', 'ridge_core_notime', 'rf_notime', 'xgb_notime'],
        'traced': ['simple', 'ridge_core', 'ridge_ext', 'rf', 'xgb'], 'traced_u50': ['simple', 'ridge_core', 'ridge_ext', 'rf', 'xgb']}
if __name__ == '__main__':
    DATA = {c: cohort(c) for c in PLAN}
    if sys.argv[1] == 'run':
        for c, names in PLAN.items():
            y = DATA[c][1]; J = [(n, r, k, a, b) for n in names for r, k, a, b in N.splits(y, 10)]
            def go(n, r, k, a, b):
                X, yy, _ = D; N.spec = spec
                return mi_fold(X, yy, a, b, SEED+100*r+k) if n == 'ridge_mi' else N.fold(n, X, yy, a, b, SEED+100*r+k)
            D = DATA[c]; out = Parallel(8, batch_size=1)(delayed(go)(*j) for j in J); P = {n: np.full((10, len(y)), np.nan) for n in names}; H = {n: np.full((10, len(y)), np.nan) for n in names}
            for (n, r, k, a, b), (p, h) in zip(J, out): P[n][r, b] = p; H[n][r, b] = h
            np.savez(PRIV/f'oof_checks_{c}.npz', y=y, **{f'p_{n}': v for n, v in P.items()}, **{f'h_{n}': v for n, v in H.items()}); print(c, 'n', len(y), 'done', flush=True)
        sys.exit()
    E = importlib.import_module('02_evaluate'); O = {}
    for c in PLAN:
        y = DATA[c][1]; n = len(y); M = {}
        for f in (f'oof_{c}', f'oof_checks_{c}'):
            if (PRIV/f'{f}.npz').exists(): z = np.load(PRIV/f'{f}.npz'); M |= {k[2:]: (z[k], z['h_'+k[2:]]) for k in z.files if k.startswith('p_')}
        if (PRIV/f'oof_tabpfn_{c}.npz').exists(): z = np.load(PRIV/f'oof_tabpfn_{c}.npz'); M['tabpfn'] = (z['p'], z['h'])
        M.pop('prevalence', None); S = list(N.splits(y, 10)); o = O[c] = {'n': n, 'deaths': int(y.sum()), 'models': {}, 'vs_ridge_core': {}, 'vs_simple': {}}
        # within-fold AUC, and an interval that allows for refitting (Nadeau and Bengio correction)
        W = {m: np.array([auc(y[b], M[m][0][r, b]) for r, k, a, b in S]) for m in M}; cor = np.sqrt(1/len(S)+np.mean([len(b)/len(a) for _, _, a, b in S])); q = T.ppf(.975, len(S)-1)
        def corrected(d): e, s = d.mean(), d.std(ddof=1)*cor; return {'est': float(e), 'ci': [float(e-q*s), float(e+q*s)]}
        rng = np.random.default_rng(SEED); I = [rng.integers(0, n, n) for _ in range(1000)]; I = [i for i in I if 2 <= y[i].sum()]
        nb = lambda p, h, t, i: ((p[:, i] >= t) & (y[i] == 1)).sum(1).mean()/len(i) - ((p[:, i] >= t) & (y[i] == 0)).sum(1).mean()/len(i)*t/(1-t)
        pooled = {m: np.array(Parallel(8)(delayed(lambda i, P: np.mean([auc(y[i], p[i]) for p in P]))(i, M[m][0]) for i in I)) for m in M}; a0 = np.arange(n); pt = {m: np.mean([auc(y, p) for p in M[m][0]]) for m in M}
        ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
        for m in M:
            P = M[m][0]; br = [np.mean((p-y)**2) for p in P]; ca = [cal(y, p) for p in P]
            o['models'][m] = {'auc': {'est': float(pt[m]), 'ci': ci(pooled[m])}, 'auc_within_fold': float(W[m].mean()), 'brier': float(np.mean(br)), 'cal_intercept': float(np.mean([x[0] for x in ca])), 'cal_slope': float(np.mean([x[1] for x in ca])), 'mean_predicted': float(P.mean())}
            for ref, key in (('ridge_core', 'vs_ridge_core'), ('simple', 'vs_simple')):
                if m != ref: o[key][m] = {'pooled': {'est': float(pt[m]-pt[ref]), 'ci': ci(pooled[m]-pooled[ref])}, 'within_fold_refit': corrected(W[m]-W[ref]), 'repeats_better': int(sum(auc(y, M[m][0][r]) > auc(y, M[ref][0][r]) for r in range(10)))}
        if c in ('main', 'u50'):
            o['net_benefit_vs_all'] = {m: {f'{t:.2f}': {'est': float(nb(M[m][0], 0, t, a0)-(y.mean()-(1-y.mean())*t/(1-t))), 'ci': ci([nb(M[m][0], 0, t, i)-(y[i].mean()-(1-y[i].mean())*t/(1-t)) for i in I])} for t in (.05, .10, .15, .20)} for m in ('simple', 'ridge_core')}
            o['net_benefit_ridge_vs_simple'] = {f'{t:.2f}': {'est': float(nb(M['ridge_core'][0], 0, t, a0)-nb(M['simple'][0], 0, t, a0)), 'ci': ci([nb(M['ridge_core'][0], 0, t, i)-nb(M['simple'][0], 0, t, i) for i in I])} for t in (.05, .10, .15, .20, .25, .30)}
    # sample size for other sizes of model, groups and assumptions
    def riley(p, phi, f): mx = 1-(phi**phi*(1-phi)**(1-phi))**2; r2 = f*mx; s2 = r2/(r2+.05*mx); return int(np.ceil(max(p/((.9-1)*np.log(1-r2/.9)), p/((s2-1)*np.log(1-r2/s2)), (1.96/.05)**2*phi*(1-phi))))
    O['sample_size'] = {c: {str(p): {str(int(100*f)): riley(p, O[c]['deaths']/O[c]['n'], f) for f in (.10, .15, .20)} for p in (3, 10, 21)} for c in ('main', 'u50')}
    # calibration by stroke type, and comparison with the published description of the cohort
    X, y, m = DATA['main']; z = np.load(PRIV/'oof_main.npz'); ty = {'isch': (X.ich == 0) & (X.sah == 0), 'ich': X.ich == 1, 'sah': X.sah == 1}
    O['by_type'] = {k: {'observed': float(y[g].mean()), **{q: float(z['p_'+q][:, g.to_numpy()].mean()) for q in ('simple', 'ridge_core')}} for k, g in ty.items()}
    XA, mA = load(); k = mA.typed.to_numpy(); ya = mA.y.to_numpy()
    O['cohort'] = {'typed': {'n': int(k.sum()), 'deaths': int(ya[k].sum()), 'age_mean': float(XA.age[k].mean()), 'age_sd': float(XA.age[k].std()), 'isch': int((k & (XA.ich == 0) & (XA.sah == 0)).sum()), 'ich': int((k & (XA.ich == 1)).sum()), 'sah': int((k & (XA.sah == 1)).sum()), 'u50': int((k & (XA.age < 50)).sum()), 'deaths_u50': int(ya[k & (XA.age < 50)].sum())}}
    json.dump(O, open(RES/'checks.json', 'w'), indent=1)
    f = lambda e: f"{e['est']:.3f} ({e['ci'][0]:.3f},{e['ci'][1]:.3f})"
    for c in PLAN:
        print('\n', c, O[c]['n'], O[c]['deaths'])
        for m, v in O[c]['models'].items(): print(f"{m:18s} AUC {f(v['auc'])} within {v['auc_within_fold']:.3f} brier {v['brier']:.4f} int {v['cal_intercept']:.2f} slope {v['cal_slope']:.2f} |vs ridge", *( [f(O[c]['vs_ridge_core'][m]['within_fold_refit']), O[c]['vs_ridge_core'][m]['repeats_better']] if m in O[c]['vs_ridge_core'] else []), '|vs simple', *([f(O[c]['vs_simple'][m]['pooled'])] if m in O[c]['vs_simple'] else []))
    print(json.dumps({k: O[k] for k in ('sample_size', 'by_type', 'cohort')})); print({k: f(v) for k, v in O['main']['net_benefit_vs_all']['ridge_core'].items()}, {k: f(v) for k, v in O['main']['net_benefit_vs_all']['simple'].items()}, {k: f(v) for k, v in O['main']['net_benefit_ridge_vs_simple'].items()})

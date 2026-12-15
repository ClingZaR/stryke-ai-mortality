"""Last checks, listed in the plan before they were run (15 Dec 2026). usage: 33_last_checks.py run. Aggregates only -> Results/last_checks.json"""
import sys, json, importlib, warnings; warnings.filterwarnings('ignore')
from common import *
from joblib import Parallel, delayed
from scipy.stats import t as T_
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
N = importlib.import_module('01_nested_cv'); M = importlib.import_module('27_no_age_main')
ci = lambda v: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]
def ridge(cols, X, y, a, b, seed):
    g = GridSearchCV(Pipeline(N.pre()+[('m', LogisticRegression(max_iter=3000))]), N.C, scoring='neg_log_loss', cv=StratifiedKFold(5, shuffle=True, random_state=seed)).fit(X[cols].iloc[a], y[a]); return g.predict_proba(X[cols].iloc[b])[:, 1]
def whole(X, y, j):
    w = np.random.default_rng(SEED+j).integers(0, len(y), len(y)); u = np.unique(w); o = []
    if y[u].sum() < 10: return None
    for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED+j).split(u, y[u])):
        tr, te = w[np.isin(w, u[a])], w[np.isin(w, u[b])]; q = [auc(y[te], M.go(m, X, y, tr, te, SEED+j*10+k)[0]) for m in ('type', 'ridge_core', 'ridge_ext')]; o.append([q[1]-q[0], q[2]-q[1]])
    return np.mean(o, 0)
if __name__ == '__main__':
    X, y, m = cohort('source'); n = len(y); S = list(N.splits(y, 10)); P = {}; O = {}
    for f in ('', 'tabpfn_', 'tabicl_'):
        z = np.load(PRIV/f'oof_noage_{f}source.npz'); P.update({k[2:]: z[k] for k in z.files if k.startswith('p_')})
    fold = {k: np.array([auc(y[b], p[r, b]) for r, _, _, b in S]) for k, p in P.items()}; O['fold_auc'] = {k: float(v.mean()) for k, v in fold.items()}
    ma = lambda p, y, i: np.mean([auc(y[i], p[r][i]) for r in range(10)])
    def boots(y):
        g = np.random.default_rng(SEED); return [i for i in (g.integers(0, len(y), len(y)) for _ in range(1000)) if 2 <= y[i].sum() < len(y)]
    I = boots(y); al = np.arange(n); O['same_set'] = {}
    for s in ('core', 'ext', 'plus'):
        for k in ('rf', 'xgb', 'catboost', 'tabpfn', 'tabicl'):
            if f'{k}_{s}' in P: p, q = P[f'{k}_{s}'], P[f'ridge_{s}']; O['same_set'][f'{k}_{s}'] = {'est': float(ma(p, y, al)-ma(q, y, al)), 'ci': ci([ma(p, y, i)-ma(q, y, i) for i in I])}
    age = pd.to_numeric(m.age if 'age' in m else X.age, errors='coerce').to_numpy()
    # recorded age added to ridge core
    Xa = X.copy(); Xa['age'] = age; R = Parallel(8, batch_size=1)(delayed(ridge)(CORE_NA+['age'], Xa, y, a, b, SEED+100*r+k) for r, k, a, b in S); p = np.zeros((10, n))
    for (r, k, a, b), v in zip(S, R): p[r, b] = v
    isch = ((X.ich == 0) & (X.sah == 0)).to_numpy()
    O['with_age'] = {'auc': {'est': float(ma(p, y, al)), 'ci': ci([ma(p, y, i) for i in I])}, 'gain': {'est': float(ma(p, y, al)-ma(P['ridge_core'], y, al)), 'ci': ci([ma(p, y, i)-ma(P['ridge_core'], y, i) for i in I])}}
    # recorded under 50
    u = np.where(age < 50)[0]; Xu, yu = X.iloc[u].reset_index(drop=True), y[u]; Su = list(N.splits(yu, 10)); K = ('type', 'ridge_core', 'ridge_ext', 'rf_ext', 'xgb_ext')
    R = iter(Parallel(8, batch_size=1)(delayed(M.go)(k, Xu, yu, a, b, SEED+100*r+f) for k in K for r, f, a, b in Su)); Pu = {}
    for k in K:
        Pu[k] = np.zeros((10, len(yu)))
        for r, f, a, b in Su: Pu[k][r, b] = next(R)[0]
    Iu = boots(yu); au = np.arange(len(yu)); cor = np.sqrt(1/50+.25); O['under_50'] = {'n': len(yu), 'deaths': int(yu.sum()), 'models': {}}
    for k in K:
        dd = np.array([auc(yu[b], Pu[k][r, b])-auc(yu[b], Pu['ridge_ext'][r, b]) for r, _, _, b in Su]); h = T_.ppf(.975, 49)*dd.std(ddof=1)*cor
        O['under_50']['models'][k] = {'auc': {'est': float(ma(Pu[k], yu, au)), 'ci': ci([ma(Pu[k], yu, i) for i in Iu])}, 'v_core': {'est': float(ma(Pu[k], yu, au)-ma(Pu['ridge_core'], yu, au)), 'ci': ci([ma(Pu[k], yu, i)-ma(Pu['ridge_core'], yu, i) for i in Iu])},
            'v_ext': {'est': float(ma(Pu[k], yu, au)-ma(Pu['ridge_ext'], yu, au)), 'ci': ci([ma(Pu[k], yu, i)-ma(Pu['ridge_ext'], yu, i) for i in Iu])}, 'v_ext_refit': {'est': float(dd.mean()), 'ci': [float(dd.mean()-h), float(dd.mean()+h)]}}
    W = np.array([w for w in Parallel(8, batch_size=1)(delayed(whole)(X, y, j) for j in range(200)) if w is not None]); O['whole'] = {'resamples': len(W)}
    for j, (k, e) in enumerate((('core_v_type', (fold['ridge_core']-fold['type']).mean()), ('ext_v_core', (fold['ridge_ext']-fold['ridge_core']).mean()))): h = 1.96*W[:, j].std(ddof=1); O['whole'][k] = {'est': float(e), 'ci': [float(e-h), float(e+h)]}
    json.dump(O, open(RES/'last_checks.json', 'w'), indent=1); print(json.dumps(O))

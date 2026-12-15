"""Tests of our own checks, written in the plan before they were run. usage: 22_check_the_checks.py quick | S | M | F. Totals only, in Results/checks_<part>.json.
F: size of the fold noise in the whole-process bootstrap, and paired AUC change with SMOTE (from saved predictions).
S: simulated studies from the trial without severity predictors, and how often the whole-process bootstrap contains the truth.
M: whole-process bootstrap in all adults."""
import sys, json, time, importlib, warnings; warnings.filterwarnings('ignore')
from common import *
from joblib import Parallel, delayed
from scipy.stats import t as T
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
N = importlib.import_module('01_nested_cv'); W = importlib.import_module('19_whole_process'); ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]

def partF():
    O = {}
    for c in ('main', 'u50'):
        _, y, _ = cohort(c); P = W.allp(c); S = list(N.splits(y, 10)); w = lambda m: np.array([auc(y[b], P[m][r, b]) for r, _, _, b in S]).reshape(10, 5).mean(1)
        O[c] = {'fold_noise_sd': {f'rf_v_{m}': float((w('rf')-w(m)).std(ddof=1)) for m in ('simple', 'ridge_core', 'ridge_ext')}}
        g = np.random.default_rng(SEED); I = [i for i in (g.integers(0, len(y), len(y)) for _ in range(1000)) if y[i].sum() >= 2]; A = lambda m, i: np.mean([auc(y[i], p[i]) for p in P[m]])
        if c == 'main':
            for a, b in (('ridge_smote', 'ridge_core'), ('rf_smote', 'rf_none'), ('ridge_weight', 'ridge_core'), ('rf_weight', 'rf_none')): O[c][f'{a}_v_{b}'] = {'est': float(A(a, np.arange(len(y)))-A(b, np.arange(len(y)))), 'ci': ci([A(a, i)-A(b, i) for i in I])}
    b = json.load(open(RES/'whole.json'))['boot_u50']
    for m in ('ridge_core', 'ridge_ext'):
        e = b[f'rf_v_{m}']; v = e['se']**2-.9*O['u50']['fold_noise_sd'][f'rf_v_{m}']**2; h = 1.96*np.sqrt(max(v, 0)); O['u50'][f'less_fold_noise_rf_v_{m}'] = {'est': e['est'], 'ci': [float(e['est']-h), float(e['est']+h)]}
    return O

# simulated studies
def mk(m, s):
    return Pipeline(N.pre()+[('m', LogisticRegression(C=.03, max_iter=3000) if m == 'ridge' else RandomForestClassifier(100, max_depth=5, min_samples_leaf=5, random_state=s, n_jobs=1))])
def one(n, k, s, cols, B):
    I = importlib.import_module('20_ist_mortality'); X, y = I.X, I.y; r = np.random.default_rng(SEED+5555*n+s)
    i = np.r_[r.choice(np.flatnonzero(y == 1), k, False), r.choice(np.flatnonzero(y == 0), n-k, False)]; rs = r.choice(np.setdiff1d(np.arange(len(y)), i), 6000, False)
    A, yy, R = X[cols].iloc[i].reset_index(drop=True), y[i], X[cols].iloc[rs]; yr = y[rs]; P = {m: np.zeros((10, n)) for m in ('ridge', 'rf')}; D, tru = [], []
    for q in range(10):
        for a, b in StratifiedKFold(5, shuffle=True, random_state=s*10+q).split(yy, yy):
            v = {}
            for m in P: f = mk(m, s).fit(A.iloc[a], yy[a]); P[m][q, b] = f.predict_proba(A.iloc[b])[:, 1]; v[m] = (auc(yy[b], P[m][q, b]), auc(yr, f.predict_proba(R)[:, 1]) if q == 0 else 0)
            D.append(v['rf'][0]-v['ridge'][0])
            if q == 0: tru.append((v['ridge'][1], v['rf'][1]))
    D = np.array(D); h = T.ppf(.975, 49)*D.std(ddof=1)*np.sqrt(1/50+.25); pe = lambda m, w: np.mean([auc(yy[w], p[w]) for p in P[m]]); al = np.arange(n); W2 = [w for w in (r.integers(0, n, n) for _ in range(400)) if yy[w].sum() >= 2]
    bt = np.percentile([pe('rf', w)-pe('ridge', w) for w in W2], [2.5, 97.5]); br = np.mean((P['rf']-yy)**2) <= np.mean((P['ridge']-yy)**2); z = [pe('ridge', al), pe('rf', al), *np.mean(tru, 0), *bt, D.mean()-h, D.mean()+h, float(br)]
    G = []
    for j in range(B):
        w = r.integers(0, n, n); u = np.unique(w)
        if yy[u].sum() < 5: continue
        v = []
        for a, b in StratifiedKFold(5, shuffle=True, random_state=s*1000+j).split(u, yy[u]):
            tr, te = np.flatnonzero(np.isin(w, u[a])), np.flatnonzero(np.isin(w, u[b])); q = [auc(yy[w][te], mk(m, s).fit(A.iloc[w[tr]], yy[w][tr]).predict_proba(A.iloc[w[te]])[:, 1]) for m in ('ridge', 'rf')]; v.append(q[1]-q[0])
        G.append(np.mean(v))
    if B: h = 1.96*np.std(G, ddof=1); z += [D.mean()-h, D.mean()+h]
    return z
def partS():
    I = importlib.import_module('20_ist_mortality'); f = RES/'checks_S.json'; O = json.load(open(f)) if f.exists() else {}; K = 200; KB = 100   # finished settings are kept, so a stopped run can go on
    for nm, cols in (('nosev', I.NOSEV), ('sev', I.SEV)):
        for n, k in ((398, 50), (333, 28)):
            if (nm == 'sev' and k == 50) or f'{nm}_{n}_{k}' in O: continue
            J = [(s, 60 if s < KB else 0) for s in range(K if nm == 'nosev' else KB)]; R = Parallel(8, batch_size=1)(delayed(one)(n, k, s, cols, B) for s, B in J); Z = np.array([z[:9] for z in R]); Q = np.array([z for z, j in zip(R, J) if j[1]]); g = float((Z[:, 3]-Z[:, 2]).mean()); cov = lambda M, a, b: float(((M[:, a] <= g) & (g <= M[:, b])).mean())
            O[f'{nm}_{n}_{k}'] = {'samples': len(Z), 'samples_whole': len(Q), 'true_auc': {'ridge': float(Z[:, 2].mean()), 'rf': float(Z[:, 3].mean())}, 'cv_auc_range': {'ridge': ci(Z[:, 0]), 'rf': ci(Z[:, 1])}, 'true_gain': g, 'estimated_gain_range': ci(Z[:, 1]-Z[:, 0]), 'cover_bootstrap': cov(Z, 4, 5), 'cover_refit': cov(Z, 6, 7), 'cover_whole': cov(Q, 9, 10), 'width_bootstrap': float(np.median(Z[:, 5]-Z[:, 4])), 'width_refit': float(np.median(Z[:, 7]-Z[:, 6])), 'width_whole': float(np.median(Q[:, 10]-Q[:, 9])),
                'rule_prefers_rf': float(((Z[:, 4] > 0) & (Z[:, 8] == 1)).mean()), 'refit_prefers_rf': float((Z[:, 6] > 0).mean()), 'whole_prefers_rf': float((Q[:, 9] > 0).mean())}
            json.dump(O, open(f, 'w'), indent=1); print(nm, n, k, json.dumps(O[f'{nm}_{n}_{k}']), flush=True)
    return O

MB = {'simple': ['age', 'ich', 'sah'], 'ridge_core': CORE, 'ridge_ext': EXT, 'rf': EXT}
def boot(X, y, b):
    r = np.random.default_rng(SEED+17000+b); i = r.integers(0, len(y), len(y)); u = np.unique(i); Xb, yb = X.iloc[i].reset_index(drop=True), y[i]; O = {m: [] for m in MB}
    for k, (a, c) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED+b).split(u, y[u])):
        tr, te = np.flatnonzero(np.isin(i, u[a])), np.flatnonzero(np.isin(i, u[c]))
        for m, cols in MB.items():
            p = Pipeline(N.pre()+[('m', LogisticRegression(C=1e6, max_iter=3000))]).fit(Xb[cols].iloc[tr], yb[tr]).predict_proba(Xb[cols].iloc[te])[:, 1] if m == 'simple' else W.fit(m, cols, Xb, yb, i, tr, te, SEED+100*b+k)
            O[m].append(auc(yb[te], p))
    return [float(np.mean(O[m])) for m in MB]
def partM():
    X, y, _ = cohort('main'); P = W.allp('main'); S = list(N.splits(y, 10)); E = {m: np.mean([auc(y[b], P[m][r, b]) for r, _, _, b in S]) for m in MB}; mm = list(MB); f = PRIV/'checks_M_part.json'; Z = json.load(open(f)) if f.exists() else []
    for s in range(len(Z), 200, 40):
        Z += Parallel(8, batch_size=1)(delayed(boot)(X, y, b) for b in range(s, s+40)); json.dump(Z, open(f, 'w')); Q = np.array(Z); O = {'samples': len(Q)}
        for a, b in (('rf', 'simple'), ('ridge_core', 'simple'), ('ridge_ext', 'simple'), ('rf', 'ridge_core'), ('rf', 'ridge_ext')):
            d = Q[:, mm.index(a)]-Q[:, mm.index(b)]; e = float(E[a]-E[b]); h = 1.96*d.std(ddof=1); O[f'{a}_v_{b}'] = {'est': e, 'ci': [float(e-h), float(e+h)], 'percentile': ci(d), 'boot_mean': float(d.mean())}
        json.dump(O, open(RES/'checks_M.json', 'w'), indent=1); print('M', len(Q), flush=True)
    return O
if __name__ == '__main__':
    t0 = time.time()
    if sys.argv[1] == 'quick':
        I = importlib.import_module('20_ist_mortality'); z = one(333, 28, 99999, I.NOSEV, 5); print(np.isfinite(z).all(), f'{time.time()-t0:.0f}s with 5 bootstrap samples'); t = time.time(); X, y, _ = cohort('main'); print(np.isfinite(boot(X, y, 9999)).all(), f'{time.time()-t:.0f}s'); sys.exit()
    for a in sys.argv[1:]: O = {'F': partF, 'S': partS, 'M': partM}[a](); json.dump(O, open(RES/f'checks_{a}.json', 'w'), indent=1); print(a, f'{time.time()-t0:.0f}s', json.dumps(O), flush=True)

"""Death within 14 days in the International Stroke Trial (public data), used to show what more deaths and a record of severity add. Plan written first.
usage: 20_ist_mortality.py quick | A | B | C | D. Results/ist_mortality_<part>.json"""
import sys, json, time, importlib, warnings; warnings.filterwarnings('ignore')
from common import *
from joblib import Parallel, delayed
from scipy.stats import t as T
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, RandomizedSearchCV, GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
N = importlib.import_module('01_nested_cv'); ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
d = pd.read_csv(ROOT/'IST_data.csv', encoding='latin1', low_memory=False); d.columns = [c.strip() for c in d.columns]
y = (pd.to_numeric(d.ID14) == 1).to_numpy().astype(int); age = pd.to_numeric(d.AGE).to_numpy(float); land = d.COUNTRY.astype(str).str.strip().to_numpy(); yes = lambda c: (d[c] == 'Y')*1.
X = pd.DataFrame({'age': age, 'male': (d.SEX == 'M')*1., 'sbp': pd.to_numeric(d.RSBP), 'delay': pd.to_numeric(d.RDELAY), 'sleep': yes('RSLEEP'), 'af': yes('RATRIAL'), 'ct': yes('RCT'), 'infarct': yes('RVISINF'), 'prior_hep': yes('RHEP24'), 'prior_asp': yes('RASP3')}); X['af_miss'] = d.RATRIAL.isna()*1.
NOSEV = list(X.columns); X['drowsy'] = (d.RCONSC == 'D')*1.; X['unconscious'] = (d.RCONSC == 'U')*1.
for i in range(1, 9): X[f'def{i}'] = yes(f'RDEF{i}'); X[f'def{i}_unk'] = (d[f'RDEF{i}'] == 'C')*1.
for t in ('TACS', 'LACS', 'POCS'): X[t] = (d.STYPE == t)*1.
SEV = list(X.columns); SETS = {'simple': ['age', 'male'], 'nosev': NOSEV, 'sev': SEV}
def spec(m):
    if m == 'ridge': return Pipeline(N.pre()+[('m', LogisticRegression(max_iter=3000))]), {'m__C': np.logspace(-3, 1.5, 10)}, 0, False
    if m == 'logit': return Pipeline(N.pre()+[('m', LogisticRegression(C=1e6, max_iter=3000))]), None, 0, False
    if m == 'rf': return Pipeline(N.pre()+[('m', RandomForestClassifier(300, random_state=SEED, n_jobs=1))]), N.RF, 15, True
    return Pipeline(N.pre()+[('m', XGBClassifier(eval_metric='logloss', random_state=SEED, n_jobs=1))]), N.XG, 20, True
def fitp(m, cols, tr, te, seed, grp=None):
    pipe, grid, it, calib = spec(m); A, yt = X[cols].iloc[tr], y[tr]
    cv = lambda s: list((StratifiedGroupKFold(5, shuffle=True, random_state=s).split(A, yt, grp[tr])) if grp is not None else StratifiedKFold(5, shuffle=True, random_state=s).split(A, yt))
    if grid: pipe = clone(pipe).set_params(**(RandomizedSearchCV(pipe, grid, n_iter=it, scoring='neg_log_loss', cv=cv(seed), refit=False, random_state=seed) if it else GridSearchCV(pipe, grid, scoring='neg_log_loss', cv=cv(seed), refit=False)).fit(A, yt).best_params_)
    p = clone(pipe).fit(A, yt).predict_proba(X[cols].iloc[te])[:, 1]
    if calib: o = cross_val_predict(pipe, A, yt, cv=cv(seed+1), method='predict_proba')[:, 1]; p = LogisticRegression(C=1e6).fit(N.lg(o), yt).predict_proba(N.lg(p))[:, 1]
    return p
MODELS = [('logit', 'simple'), ('ridge', 'nosev'), ('ridge', 'sev'), ('rf', 'sev'), ('xgb', 'nosev'), ('xgb', 'sev')]
def partA():
    n = pd.Series(y).groupby(land).sum(); G = np.where(np.isin(land, n[n >= 20].index), land, 'others'); gs = sorted(set(G)); J = [(m, s, g) for m, s in MODELS for g in gs]
    out = Parallel(8, batch_size=1)(delayed(fitp)(m, SETS[s], np.flatnonzero(G != g), np.flatnonzero(G == g), SEED, G) for m, s, g in J); P = {f'{m}_{s}': np.zeros(len(y)) for m, s in MODELS}
    for (m, s, g), p in zip(J, out): P[f'{m}_{s}'][G == g] = p
    r = np.random.default_rng(SEED); ix = {g: np.flatnonzero(G == g) for g in gs}; I = [np.concatenate([r.choice(ix[g], len(ix[g])) for g in r.choice(gs, len(gs))]) for _ in range(1000)]; O = {'n': len(y), 'deaths': int(y.sum()), 'country_groups': len(gs), 'groups': {}}; ref = 'ridge_sev'
    for a, k in (('all', age > 0), ('under_55', age < 55), ('under_50', age < 50), ('under_65', age < 65)):
        J2 = [i[k[i]] for i in I]; J2 = [i for i in J2 if y[i].sum() >= 5]; o = {'n': int(k.sum()), 'deaths': int(y[k].sum()), 'models': {}}; B = {}
        for m, p in P.items(): B[m] = np.array(Parallel(8)(delayed(auc)(y[i], p[i]) for i in J2))
        for m, p in P.items():
            e = (p-y)**2; pv = lambda i: ((y[i]-y[i].mean())**2).mean()-e[i].mean(); c, s = cal(y[k], p[k]); w = np.flatnonzero(k); cs = np.array([cal(y[i], p[i]) for i in J2[:300]])
            o['models'][m] = {'auc': {'est': float(auc(y[k], p[k])), 'ci': ci(B[m])}, 'gain_v_ref': {'est': float(auc(y[k], p[k])-auc(y[k], P[ref][k])), 'ci': ci(B[m]-B[ref])}, 'brier': float(e[k].mean()), 'brier_gain': {'est': float(pv(w)), 'ci': ci([pv(i) for i in J2])}, 'cal_int': float(c), 'cal_slope': {'est': float(s), 'ci': ci(cs[:, 1])}, 'mean_pred': float(p[k].mean()), 'observed': float(y[k].mean())}
        o['severity_gain'] = {'est': float(auc(y[k], P['ridge_sev'][k])-auc(y[k], P['ridge_nosev'][k])), 'ci': ci(B['ridge_sev']-B['ridge_nosev'])}; O['groups'][a] = o
    v = [auc(y[G == g], P[ref][G == g]) for g in gs]; O['by_country'] = {'low': float(min(v)), 'median': float(np.median(v)), 'high': float(max(v))}
    b = np.quantile(P[ref], np.linspace(0, 1, 11)); q = np.clip(np.searchsorted(b, P[ref], side='right')-1, 0, 9); O['deciles'] = [{'pred': float(P[ref][q == j].mean()), 'obs': float(y[q == j].mean())} for j in range(10)]; return O
DEV = np.flatnonzero(np.isin(land, ['UK', 'ITAL'])); OUT = np.flatnonzero(~np.isin(land, ['UK', 'ITAL'])); BM = [('logit', 'simple'), ('ridge', 'nosev'), ('ridge', 'sev'), ('rf', 'sev'), ('xgb', 'sev')]
def draw(k, s): r = np.random.default_rng(SEED+100000*k+s); a, b = DEV[y[DEV] == 1], DEV[y[DEV] == 0]; return np.r_[r.choice(a, k, False), r.choice(b, int(round(k*len(b)/len(a))), False)]
def oneB(m, c, k, s): tr = draw(k, s); p = fitp(m, SETS[c], tr, OUT, SEED+s); return auc(y[OUT], p), cal(y[OUT], p)[1], float(((y[OUT]-y[OUT].mean())**2).mean()-((p-y[OUT])**2).mean())
def partB():
    Z = [(k, 100 if k <= 200 else 30) for k in (25, 50, 100, 200, 400, 800) if k <= y[DEV].sum()]; J = [(m, c, k, s) for m, c in BM for k, q in Z for s in range(q)]; R = Parallel(8, batch_size=1)(delayed(oneB)(*j) for j in J)
    O = {'dev_n': len(DEV), 'dev_deaths': int(y[DEV].sum()), 'test_n': len(OUT), 'test_deaths': int(y[OUT].sum()), 'curve': {}, 'rf_better': {}}; g = lambda m, c, k: np.array([r for j, r in zip(J, R) if j[:3] == (m, c, k)])
    for m, c in BM: O['curve'][f'{m}_{c}'] = [{'deaths': k, 'patients': int(len(draw(k, 0))), 'draws': q, 'auc': float(g(m, c, k)[:, 0].mean()), 'low': float(np.percentile(g(m, c, k)[:, 0], 5)), 'high': float(np.percentile(g(m, c, k)[:, 0], 95)), 'slope': float(np.median(g(m, c, k)[:, 1])), 'brier_gain': float(g(m, c, k)[:, 2].mean())} for k, q in Z]
    for k, q in Z: O['rf_better'][str(k)] = float((g('rf', 'sev', k)[:, 0] > g('ridge', 'sev', k)[:, 0]).mean())
    return O
def oneC(n, k, s):
    r = np.random.default_rng(SEED+777*n+s); i = np.r_[r.choice(np.flatnonzero(y == 1), k, False), r.choice(np.flatnonzero(y == 0), n-k, False)]; rest = np.setdiff1d(np.arange(len(y)), i); A, yy = X[SEV].iloc[i].reset_index(drop=True), y[i]
    mk = {'ridge': lambda: Pipeline(N.pre()+[('m', LogisticRegression(C=.03, max_iter=3000))]), 'rf': lambda: Pipeline(N.pre()+[('m', RandomForestClassifier(150, max_depth=5, min_samples_leaf=5, random_state=s, n_jobs=1))])}
    P = {m: np.zeros((10, n)) for m in mk}; F = {m: [] for m in mk}; tru = {m: [] for m in mk}; rs = r.choice(rest, 6000, False); S = [(q, a, b) for q in range(10) for a, b in StratifiedKFold(5, shuffle=True, random_state=s*10+q).split(yy, yy)]
    for m in mk:
        for q, a, b in S:
            f = mk[m]().fit(A.iloc[a], yy[a]); P[m][q, b] = f.predict_proba(A.iloc[b])[:, 1]; F[m].append(auc(yy[b], P[m][q, b]))
            if q == 0: tru[m].append(auc(y[rs], f.predict_proba(X[SEV].iloc[rs])[:, 1]))
    D = np.array(F['rf'])-np.array(F['ridge']); h = T.ppf(.975, 49)*D.std(ddof=1)*np.sqrt(1/50+.25); pe = lambda m, w: np.mean([auc(yy[w], p[w]) for p in P[m]]); al = np.arange(n); W = [r.integers(0, n, n) for _ in range(400)]; W = [w for w in W if yy[w].sum() >= 2]; bt = np.percentile([pe('rf', w)-pe('ridge', w) for w in W], [2.5, 97.5])
    br = np.mean((P['rf']-yy)**2) <= np.mean((P['ridge']-yy)**2); return [pe('ridge', al), pe('rf', al), np.mean(tru['ridge']), np.mean(tru['rf']), *bt, D.mean()-h, D.mean()+h, float(br)]
def partC():
    O = {}
    for n, k in ((398, 50), (333, 28)):
        Z = np.array(Parallel(8, batch_size=1)(delayed(oneC)(n, k, s) for s in range(200))); g = float((Z[:, 3]-Z[:, 2]).mean()); cov = lambda a, b, t: float(((Z[:, a] <= t) & (t <= Z[:, b])).mean()); own = Z[:, 3]-Z[:, 2]; est = Z[:, 1]-Z[:, 0]
        O[f'{n}_{k}'] = {'samples': 200, 'true_auc': {'ridge': float(Z[:, 2].mean()), 'rf': float(Z[:, 3].mean())}, 'cv_auc_range': {'ridge': ci(Z[:, 0]), 'rf': ci(Z[:, 1])}, 'true_gain': g, 'estimated_gain_range': ci(est), 'estimated_gain_mean': float(est.mean()), 'cover_bootstrap': cov(4, 5, g), 'cover_refit': cov(6, 7, g), 'cover_bootstrap_own': cov(4, 5, own), 'cover_refit_own': cov(6, 7, own),
            'width_bootstrap': float(np.median(Z[:, 5]-Z[:, 4])), 'width_refit': float(np.median(Z[:, 7]-Z[:, 6])), 'rule_prefers_rf': float(((Z[:, 4] > 0) & (Z[:, 8] == 1)).mean()), 'refit_prefers_rf': float((Z[:, 6] > 0).mean()), 'bootstrap_prefers_ridge': float((Z[:, 5] < 0).mean()), 'refit_prefers_ridge': float((Z[:, 7] < 0).mean()), 'cv_picks_worse': float((np.sign(est) != np.sign(g)).mean())}
    return O
def partD():
    H, yh, _ = cohort('main'); k = ((H.ich == 0) & (H.sah == 0)).to_numpy(); H, yh = H[k], yh[k]; c = ['age', 'male', 'sbp']; f = Pipeline(N.pre()+[('m', LogisticRegression(C=1e6, max_iter=3000))]).fit(X[c], y); p = f.predict_proba(H[c])[:, 1]; r = np.random.default_rng(SEED); I = [i for i in (r.integers(0, len(yh), len(yh)) for _ in range(1000)) if yh[i].sum() >= 2]; a, b = cal(yh, p)
    return {'n': len(yh), 'deaths': int(yh.sum()), 'auc': {'est': float(auc(yh, p)), 'ci': ci([auc(yh[i], p[i]) for i in I])}, 'mean_pred': float(p.mean()), 'observed': float(yh.mean()), 'cal_slope': float(b)}
if __name__ == '__main__':
    t0 = time.time()
    if sys.argv[1] == 'quick':
        for m, c in BM: t = time.time(); r = oneB(m, c, 50, 9999); t1 = time.time(); r2 = oneB(m, c, 400, 9999); print(m, c, f'{t1-t:.1f}s {time.time()-t1:.1f}s', np.isfinite(r).all() and np.isfinite(r2).all())
        t = time.time(); print('C', np.isfinite(oneC(398, 50, 9999)).all(), f'{time.time()-t:.1f}s'); sys.exit()
    for a in sys.argv[1:]: O = {'A': partA, 'B': partB, 'C': partC, 'D': partD}[a](); json.dump(O, open(RES/f'ist_mortality_{a}.json', 'w'), indent=1); print(a, f'{time.time()-t0:.0f}s', json.dumps(O), flush=True)

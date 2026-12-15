"""Checks added after the results without age had been seen. Listed in the plan before they were run (15 Dec 2026). usage: 32_review_checks.py run
Aggregates only -> Results/review_checks.json"""
import os, sys, json, importlib, warnings; warnings.filterwarnings('ignore')
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
from common import *
from joblib import Parallel, delayed
from scipy.stats import t as T_
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
N = importlib.import_module('01_nested_cv'); M = importlib.import_module('27_no_age_main'); Tm = importlib.import_module('28_temporal')
ci = lambda v: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]
NOTIME = [c for c in CORE_NA if c not in ('sbp', 'dbp', 'inr')]; NOFLAG = [c for c in M.EXT_NA if not c.endswith('_miss')]

def small(kind, X, y, a, b, seed):
    inner = StratifiedKFold(5, shuffle=True, random_state=seed); lr = LogisticRegression(max_iter=3000)
    if kind != 'mi':
        cols = NOTIME if kind == 'notime' else NOFLAG
        g = GridSearchCV(Pipeline(N.pre()+[('m', lr)]), N.C, scoring='neg_log_loss', cv=inner).fit(X[cols].iloc[a], y[a]); return g.predict_proba(X[cols].iloc[b])[:, 1]
    out = []
    for j in range(10):
        w = N.pre()[0][1].fit(X[CORE_NA].iloc[a]); A, B = w.transform(X[CORE_NA].iloc[a]), w.transform(X[CORE_NA].iloc[b])
        imp = IterativeImputer(max_iter=10, sample_posterior=True, random_state=seed*100+j).fit(A)
        g = GridSearchCV(Pipeline([('s', StandardScaler()), ('m', lr)]), N.C, scoring='neg_log_loss', cv=inner).fit(imp.transform(A), y[a]); out.append(g.predict_proba(imp.transform(B))[:, 1])
    return np.mean(out, 0)

if __name__ == '__main__':
    X, y, m = cohort('source'); n = len(y); S = list(N.splits(y, 10)); P, H = {}, {}; O = {}
    for f in ('', 'tabpfn_', 'tabicl_', 'resamp_'):
        z = np.load(PRIV/f'oof_noage_{f}source.npz'); P.update({k[2:]: z[k] for k in z.files if k.startswith('p_')}); H.update({k[2:]: z[k] for k in z.files if k.startswith('h_')})
    g = np.random.default_rng(SEED); I = [i for i in (g.integers(0, n, n) for _ in range(1000)) if 2 <= y[i].sum() < n]
    ma = lambda p, i: np.mean([auc(y[i], p[r][i]) for r in range(10)]); al = np.arange(n); cor = np.sqrt(1/50+np.mean([len(b)/len(a) for _, _, a, b in S]))
    def gain(p, q, level=.975):
        dd = np.array([auc(y[b], p[r, b])-auc(y[b], q[r, b]) for r, _, _, b in S]); h = T_.ppf(level, 49)*dd.std(ddof=1)*cor; return {'est': float(dd.mean()), 'ci': [float(dd.mean()-h), float(dd.mean()+h)]}
    boot = lambda p, q: {'est': float(ma(p, al)-ma(q, al)), 'ci': ci([ma(p, i)-ma(q, i) for i in I])}
    FL = ('rf_ext', 'xgb_ext', 'catboost_ext', 'tabpfn_ext', 'tabicl_ext')
    O['same_set'] = {k: {'bootstrap': boot(P[k], P['ridge_ext']), 'refit': gain(P[k], P['ridge_ext'])} for k in FL}
    O['bonferroni'] = {k: gain(P[k], P['ridge_core'], 1-.025/21) for k in P if k != 'ridge_core'}; O['core_v_type'] = {'bootstrap': boot(P['ridge_core'], P['type']), 'refit': gain(P['ridge_core'], P['type'])}
    G = {'isch': ((X.ich == 0) & (X.sah == 0)).to_numpy(), 'ich': (X.ich == 1).to_numpy(), 'sah': (X.sah == 1).to_numpy()}
    def within(p, i):
        num = den = 0
        for k in G.values():
            j = i[k[i]]; w = y[j].sum()*(len(j)-y[j].sum())
            if w: num += w*np.mean([auc(y[j], p[r][j]) for r in range(10)]); den += w
        return num/den
    O['by_type'] = {}
    for k in ('type', 'ridge_core', 'ridge_ext', 'rf_ext', 'tabicl_ext'):
        d = {'mean_pred': {t: float(P[k][:, q].mean()) for t, q in G.items()}}
        if k != 'type':
            d['same_type'] = {'est': float(within(P[k], al)), 'ci': ci([within(P[k], i) for i in I])}; d['auc'] = {}
            for t, q in G.items():
                f = lambda i: np.mean([auc(y[i], P[k][r][i]) for r in range(10)]) if 0 < y[i].sum() < len(i) else np.nan
                d['auc'][t] = {'est': float(f(al[q])), 'ci': ci([f(i[q[i]]) for i in I])}
        O['by_type'][k] = d
    # explained variation seen in cross-validation (Cox-Snell from the log loss gain), as a share of its maximum
    phi = y.mean(); mx = 1-(phi**phi*(1-phi)**(1-phi))**2; J = json.load(open(RES/'noage_source.json'))['models']; O['r2'] = {}
    for k, p in (('type', 2), ('ridge_core', 9), ('ridge_ext', 20)):
        s = (1-np.exp(-2*J[k]['ll_gain']['est']))/mx; O['r2'][k] = {'share': float(s), 'needed': Tm.riley(p, phi, s)}
    # sensitivity models
    Rr = Parallel(8, batch_size=1)(delayed(small)(q, X, y, a, b, SEED+100*r+k) for q in ('notime', 'noflag', 'mi') for r, k, a, b in S); it = iter(Rr); O['sensitivity'] = {}
    for q in ('notime', 'noflag', 'mi'):
        p = np.full((10, n), np.nan)
        for r, k, a, b in S: p[r, b] = next(it)
        ref = 'ridge_ext' if q == 'noflag' else 'ridge_core'; O['sensitivity'][q] = {'auc': {'est': float(ma(p, al)), 'ci': ci([ma(p, i) for i in I])}, 'full_v_this': boot(P[ref], p), 'full_v_this_refit': gain(P[ref], p)}
    # net benefit against stroke type, and sensitivity reached
    nb = lambda p, i, t: np.mean([((p[r][i] >= t) & (y[i] == 1)).mean()-((p[r][i] >= t) & (y[i] == 0)).mean()*t/(1-t) for r in range(10)])
    O['nb_core_v_type'] = {f'{t:.2f}': {'est': float(nb(P['ridge_core'], al, t)-nb(P['type'], al, t)), 'ci': ci([nb(P['ridge_core'], i, t)-nb(P['type'], i, t) for i in I])} for t in (.1, .15)}
    O['sens_reached'] = {k: float(np.mean([(P[k][r] >= H[k][r])[y == 1].mean() for r in range(10)])) for k in ('type', 'ridge_core', 'ridge_ext')}
    # later years
    yr = m.year.to_numpy(); tr, te = np.where(yr <= 2020)[0], np.where(yr >= 2021)[0]; yt = y[te]; Q = {}
    from tabicl import TabICLClassifier; from tabpfn import TabPFNClassifier; from tabpfn.constants import ModelVersion
    import socket
    def _blocked(*a, **k): raise OSError('network blocked while hospital data is loaded')
    for k in ('type', 'ridge_core', 'firth_core', 'ridge_ext', 'rf_ext', 'xgb_ext', 'catboost_ext'): Q[k] = M.go(k, X, y, tr, te, SEED)[0]
    socket.socket.connect = _blocked; socket.socket.connect_ex = _blocked; socket.create_connection = _blocked
    A = X[M.EXT_NA].to_numpy(float); Q['tabpfn_ext'] = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device='cuda', random_state=SEED).fit(A[tr], y[tr]).predict_proba(A[te])[:, 1]
    Q['tabicl_ext'] = TabICLClassifier(random_state=SEED).fit(A[tr], y[tr]).predict_proba(A[te])[:, 1]
    g = np.random.default_rng(SEED); It = [i for i in (g.integers(0, len(te), len(te)) for _ in range(2000)) if 2 <= yt[i].sum() < len(te)]; L = {}
    for k, p in Q.items():
        c = cal(yt, p); L[k] = {'auc': {'est': float(auc(yt, p)), 'ci': ci([auc(yt[i], p[i]) for i in It])}, 'mean_pred': float(p.mean()), 'cal_slope': float(c[1]), 'cal_slope_ci': ci([cal(yt[i], p[i])[1] for i in It]),
                                'brier_gain': {'est': float(np.mean((y[tr].mean()-yt)**2)-np.mean((p-yt)**2)), 'ci': ci([np.mean((y[tr].mean()-yt[i])**2)-np.mean((p[i]-yt[i])**2) for i in It])}}
        for ref in ('ridge_core', 'ridge_ext'):
            if k != ref: L[k]['v_'+ref] = {'est': float(auc(yt, p)-auc(yt, Q[ref])), 'ci': ci([auc(yt[i], p[i])-auc(yt[i], Q[ref][i]) for i in It])}
    O['later'] = L; O['period'] = {t: {'early_n': int(q[tr].sum()), 'early_d': int(y[tr][q[tr]].sum()), 'late_n': int(q[te].sum()), 'late_d': int(yt[q[te]].sum())} for t, q in G.items()}
    # published counts (Siddiq et al. 2026, Tables 1 and 2) and the age column
    d = pd.read_csv(ROOT/'clean_data.csv', encoding='utf-8-sig'); d.columns = [c.strip() for c in d.columns]; t = d[d[T].notna()]; yn = lambda c: t[c].astype(str).str.strip().str.lower()
    V = {'htn': ('Known case of Hypertension (YES/NO)', 'yes', 175), 'dm': ('known case of diabetes (YES/NO)', 'yes', 94), 'chd': ('known case of coronary heart disease (YES/NO)', 'yes', 27), 'prev_stroke': ('Personal previous history of stoke (YES/NO)', 'yes', 17),
         'lvh': ('ECG at admission', 'lvh', 45), 'ecg_normal': ('ECG at admission', 'normal sinus rhythm', 141), 'lysis': ('IV fibrinolytic therapy is given (YES/NO)', 'yes', 37), 'aspirin': ('Aspirin administered (YES/NO)', 'yes', 177), 'laa': ('Large-artery atherosclerosis (YES/NO)', 'yes', 60), 'svd': ('Small-vessel disease (YES/NO)', 'yes', 48), 'undetermined': ('Undetermined cause of stroke (YES/NO)', 'yes', 196)}
    O['counts'] = {k: {'published': p, 'ours': int((yn(c) == v).sum())} for k, (c, v, p) in V.items()}
    a = pd.to_numeric(d.Age, errors='coerce'); u = a[a < 50]; O['age_rows_under_50'] = {'n': int(len(u)), 'mean': float(u.mean()), 'sd': float(u.std())}
    s = d[T].astype(str).str.lower(); O['age_50_by_type'] = {k: int((s.str.contains(q) & (a >= 50)).sum()) for k, q in (('ich', '^hemorrhagic'), ('sah', 'subarach'))}
    O['untyped'] = {'rows': int(d[T].isna().sum())}
    json.dump(O, open(RES/'review_checks.json', 'w'), indent=1); print(json.dumps(O))

"""Added checks, written in the plan before they were run. usage: 19_whole_process.py quick | run. Aggregates only, in Results/whole.json.
1: bootstrap of the whole modelling process under 50. 2: flexible models on the core set and without missing-value flags. 3: half of the training patients. 4: splits of saved predictions."""
import sys, json, time, importlib, warnings; warnings.filterwarnings('ignore')
from common import *
from joblib import Parallel, delayed
from scipy.stats import t as T
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GridSearchCV, RandomizedSearchCV
N = importlib.import_module('01_nested_cv'); ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
NOFLAG = [c for c in EXT if not c.endswith('_miss')]
def fit(name, cols, X, y, g, tr, te, seed):
    """Same steps as 01_nested_cv.fold, but copies of a patient (same g) never sit on both sides of a split."""
    _, pipe, grid, it, calib = N.spec(name); A, B = X[cols].iloc[tr], X[cols].iloc[te]; yt, gt = y[tr], g[tr]
    def inner(s):
        u, i = np.unique(gt, return_index=True); return [(np.flatnonzero(np.isin(gt, u[a])), np.flatnonzero(np.isin(gt, u[b]))) for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(u, yt[i])]
    s = RandomizedSearchCV(pipe, grid, n_iter=it, scoring='neg_log_loss', cv=inner(seed), refit=False, random_state=seed) if it else GridSearchCV(pipe, grid, scoring='neg_log_loss', cv=inner(seed), refit=False)
    best = clone(pipe).set_params(**s.fit(A, yt).best_params_); p = clone(best).fit(A, yt).predict_proba(B)[:, 1]
    if calib:
        o = np.zeros(len(tr))
        for a, b in inner(seed+1): o[b] = clone(best).fit(A.iloc[a], yt[a]).predict_proba(A.iloc[b])[:, 1]
        p = LogisticRegression(C=1e6).fit(N.lg(o), yt).predict_proba(N.lg(p))[:, 1]
    return p
MB = {'ridge_core': CORE, 'ridge_ext': EXT, 'rf': EXT}
def boot(X, y, b):
    r = np.random.default_rng(SEED+7000+b); i = r.integers(0, len(y), len(y)); u = np.unique(i)
    if y[u].sum() < 10: return None
    Xb, yb = X.iloc[i].reset_index(drop=True), y[i]; W = {m: [] for m in MB}
    for k, (a, c) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED+b).split(u, y[u])):
        tr, te = np.flatnonzero(np.isin(i, u[a])), np.flatnonzero(np.isin(i, u[c]))
        for m, cols in MB.items(): W[m].append(auc(yb[te], fit(m, cols, Xb, yb, i, tr, te, SEED+100*b+k)))
    return [float(np.mean(W[m])) for m in MB]
def half(n, X, y, r, k, a, b):
    g = np.random.default_rng(SEED+1000*r+10*k+50); tr = np.concatenate([g.choice(a[y[a] == v], int(round(.5*(y[a] == v).sum())), False) for v in (0, 1)]); return auc(y[b], N.fold(n, X, y, np.sort(tr), b, SEED+100*r+k)[0])
def allp(c):
    z = np.load(PRIV/f'oof_{c}.npz'); M = {k[2:]: z[k] for k in z.files if k.startswith('p_')}; M['tabpfn'] = np.load(PRIV/f'oof_tabpfn_{c}.npz')['p']; return M
if __name__ == '__main__':
    t0 = time.time(); D = {c: cohort(c) for c in ('main', 'u50')}; Xu, yu, _ = D['u50']
    if sys.argv[1] == 'quick':
        print(all(np.isfinite(boot(Xu, yu, 0))), f'one bootstrap sample {time.time()-t0:.0f}s'); sys.exit()
    O = {}; save = lambda: json.dump(O, open(RES/'whole.json', 'w'), indent=1)
    S = {c: list(N.splits(D[c][1], 10)) for c in D}; P = {c: allp(c) for c in D}; q = T.ppf(.975, 49)
    cor = {c: np.sqrt(1/50+np.mean([len(b)/len(a) for _, _, a, b in S[c]])) for c in D}; wf = lambda c, M: np.array([auc(D[c][1][b], M[r, b]) for r, _, _, b in S[c]])
    iv = lambda d, c: {'est': float(d.mean()), 'ci': [float(d.mean()-q*d.std(ddof=1)*cor[c]), float(d.mean()+q*d.std(ddof=1)*cor[c])]}
    # 4. from saved predictions
    for c in D:
        X, y, m = D[c]; n = len(y); g = np.random.default_rng(SEED); I = [g.integers(0, n, n) for _ in range(1000)]; O[c] = {}; pv = y.mean(); ll = lambda p, y: -(y*np.log(np.clip(p, 1e-4, 1))+(1-y)*np.log(np.clip(1-p, 1e-4, 1)))
        O[c]['logloss_gain'] = {}
        for k in ('simple', 'ridge_core', 'ridge_ext', 'rf', 'xgb', 'tabpfn'):
            e = ll(P[c][k], y).mean(0); O[c]['logloss_gain'][k] = {'est': float(ll(pv, y).mean()-e.mean()), 'ci': ci([ll(y[i].mean(), y[i]).mean()-e[i].mean() for i in I if y[i].sum()])}
        names = ['ridge_ext', 'rf', 'xgb', 'tabpfn']; A = lambda k, i: np.mean([auc(y[i], p[i]) for p in P[c][k]]); I2 = [i for i in I if y[i].sum() >= 2]; al = np.arange(n)
        B = {k: np.array(Parallel(8)(delayed(A)(k, i) for i in I2)) for k in names+['ridge_core']}; G = np.c_[[B[k]-B['ridge_core'] for k in names]].T; E = np.array([A(k, al)-A('ridge_core', al) for k in names]); se = G.std(0, ddof=1)
        cr = float(np.percentile(np.abs((G-G.mean(0))/se).max(1), 95)); O[c]['simultaneous'] = {'critical': cr, 'models': {k: {'est': float(E[j]), 'ci': [float(E[j]-cr*se[j]), float(E[j]+cr*se[j])]} for j, k in enumerate(names)}}
        ty = np.where(X.ich == 1, 1, np.where(X.sah == 1, 2, 0)); o = (X.age >= 50).to_numpy(); ds, sv = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        def pairs(k, mask):
            v = [((p[ds][:, None] > p[sv][None])+.5*(p[ds][:, None] == p[sv][None]))[mask].mean() for p in P[c][k]]; return {'share': float(mask.mean()), 'auc': float(np.mean(v))}
        Mk = {'same_type': ty[ds][:, None] == ty[sv][None]}
        if c == 'main': od, os_ = o[ds][:, None], o[sv][None]; Mk.update(both_young=~od & ~os_, both_old=od & os_, died_old_survived_young=od & ~os_, died_young_survived_old=~od & os_)
        O[c]['pairs'] = {k: {a: pairs(k, v) for a, v in Mk.items()} for k in ('simple', 'ridge_core', 'rf', 'tabpfn')}
        if c == 'main': keep = np.flatnonzero(m.inraw.to_numpy() | (ty == 2)); O[c]['no_odd'] = {k: float(A(k, keep)) for k in ('simple', 'ridge_core', 'rf')}; O[c]['no_odd']['n'] = len(keep)
    save(); print('saved predictions done', f'{time.time()-t0:.0f}s', flush=True)
    # 2. predictors v method
    J = [(c, n, l, s) for c in D for n in ('rf', 'xgb') for l in ('core', 'noflag') for s in S[c]]
    def one(c, n, l, s): r, k, a, b = s; X, y, _ = D[c]; return fit(n, CORE if l == 'core' else NOFLAG, X, y, np.arange(len(y)), a, b, SEED+100*r+k)
    out = Parallel(8, batch_size=1)(delayed(one)(*j) for j in J)
    for c in D:
        O[c]['ablation'] = {}; y = D[c][1]
        for n in ('rf', 'xgb'):
            for l in ('core', 'noflag'):
                M = np.full((10, len(y)), np.nan)
                for (c2, n2, l2, s), p in zip(J, out):
                    if (c2, n2, l2) == (c, n, l): M[s[0], s[3]] = p
                w = wf(c, M); O[c]['ablation'][f'{n}_{l}'] = {'auc': float(np.mean([auc(y, p) for p in M])), 'auc_within': float(w.mean()), 'brier': float(np.mean((M-y)**2)), 'v_ridge_core': iv(w-wf(c, P[c]['ridge_core']), c), 'v_ridge_ext': iv(w-wf(c, P[c]['ridge_ext']), c), 'full_model_v_this': iv(wf(c, P[c][n])-w, c)}
    save(); print('ablation done', f'{time.time()-t0:.0f}s', flush=True)
    # 3. half of the training patients
    J = [(c, n, s) for c in D for n in ('simple', 'ridge_core', 'rf') for s in S[c]]; out = Parallel(8, batch_size=1)(delayed(half)(n, D[c][0], D[c][1], *s) for c, n, s in J)
    for c in D:
        O[c]['half'] = {'deaths_full': float(np.mean([D[c][1][a].sum() for _, _, a, _ in S[c]]))}; O[c]['half']['deaths_half'] = O[c]['half']['deaths_full']/2
        for n in ('simple', 'ridge_core', 'rf'): h = np.array([v for j, v in zip(J, out) if j[:2] == (c, n)]); f = wf(c, P[c][n]); O[c]['half'][n] = {'auc_half': float(h.mean()), 'auc_full': float(f.mean()), 'change': iv(f-h, c)}
    save(); print('half done', f'{time.time()-t0:.0f}s', flush=True)
    # 1. whole process
    Z = []; K = 200
    for s in range(0, K, 40):
        Z += [z for z in Parallel(8, batch_size=1)(delayed(boot)(Xu, yu, b) for b in range(s, s+40)) if z]; Q = np.array(Z); W = {m: wf('u50', P['u50'][m]).mean() for m in MB}; mm = list(MB); O['boot_u50'] = {'samples': len(Q), 'auc': {m: {'est': float(W[m]), 'boot_mean': float(Q[:, j].mean()), 'se': float(Q[:, j].std(ddof=1))} for j, m in enumerate(mm)}}
        for a, b in (('rf', 'ridge_core'), ('rf', 'ridge_ext'), ('ridge_ext', 'ridge_core')): d = Q[:, mm.index(a)]-Q[:, mm.index(b)]; e = float(W[a]-W[b]); h = 1.96*d.std(ddof=1); O['boot_u50'][f'{a}_v_{b}'] = {'est': e, 'ci': [float(e-h), float(e+h)], 'percentile': ci(d), 'boot_mean': float(d.mean()), 'se': float(d.std(ddof=1))}
        save(); print('whole process', len(Q), f'{time.time()-t0:.0f}s', flush=True)

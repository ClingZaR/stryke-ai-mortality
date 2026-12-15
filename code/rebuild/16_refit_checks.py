"""Further checks, added after the main results. 1: learning curve by number of deaths in training. 2: within-fold gain under 50 with and without the refitting correction.
3: how much one patient's predicted risk moves between repeats. Aggregates only, in Results/refit.json."""
import json, importlib, warnings; warnings.filterwarnings('ignore')
from common import *
from joblib import Parallel, delayed
from scipy.stats import t as T
N = importlib.import_module('01_nested_cv'); O = {}; ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
def preds(c):
    z = np.load(PRIV/f'oof_{c}.npz'); M = {k[2:]: z[k] for k in z.files if k.startswith('p_')}; M['tabpfn'] = np.load(PRIV/f'oof_tabpfn_{c}.npz')['p']; return M
X, y, _ = cohort('main'); S = list(N.splits(y, 10)); P = preds('main'); MOD = ('simple', 'ridge_core', 'rf')
# 1. keep a share of the training patients, deaths and survivors alike; the test folds stay the same
def part(n, f, r, k, a, b):
    g = np.random.default_rng(SEED+1000*r+10*k+int(100*f)); tr = np.concatenate([g.choice(a[y[a] == v], int(round(f*(y[a] == v).sum())), False) for v in (0, 1)])
    p, _ = N.fold(n, X, y, np.sort(tr), b, SEED+100*r+k); return auc(y[b], p), float(np.mean((p-y[b])**2)), int(y[tr].sum())
if __name__ == '__main__':
    J = [(n, f, r, k, a, b) for n in MOD for f in (.25, .5, .75) for r, k, a, b in S]; R = Parallel(8, batch_size=1)(delayed(part)(*j) for j in J); O['curve'] = {}
    for n in MOD:
        O['curve'][n] = []
        for f in (.25, .5, .75):
            z = [v for j, v in zip(J, R) if j[0] == n and j[1] == f]; byr = np.array([v[0] for v in z]).reshape(10, 5).mean(1); O['curve'][n].append({'deaths': float(np.mean([v[2] for v in z])), 'auc': float(byr.mean()), 'low': float(byr.min()), 'high': float(byr.max()), 'brier': float(np.mean([v[1] for v in z]))})
        byr = np.array([auc(y[b], P[n][r, b]) for r, k, a, b in S]).reshape(10, 5).mean(1); O['curve'][n].append({'deaths': float(np.mean([y[a].sum() for _, _, a, _ in S])), 'auc': float(byr.mean()), 'low': float(byr.min()), 'high': float(byr.max()), 'brier': float(np.mean((P[n]-y)**2))})
    # 2. the two changes taken apart. Patients are resampled inside each test fold's predictions, keeping the fitted models
    for c in ('main', 'u50'):
        Xc, yc, _ = cohort(c); M = preds(c); Sc = list(N.splits(yc, 10)); cor = np.sqrt(1/50+np.mean([len(b)/len(a) for _, _, a, b in Sc])); q = T.ppf(.975, 49)
        def wf(m, w):
            o = []
            for r, k, a, b in Sc:
                ww = w[b]
                if ww[yc[b] == 1].sum() == 0: continue
                o.append(auc(yc[b], M[m][r, b], ww))
            return np.mean(o)
        g = np.random.default_rng(SEED); Ws = [np.bincount(g.integers(0, len(yc), len(yc)), minlength=len(yc)).astype(float) for _ in range(1000)]; one = np.ones(len(yc)); names = ('simple', 'ridge_core', 'ridge_ext', 'rf', 'xgb', 'tabpfn')
        B = {m: np.array(Parallel(8)(delayed(wf)(m, w) for w in Ws)) for m in names}; E = {m: wf(m, one) for m in names}; O[f'within_{c}'] = {'auc': {m: {'est': float(E[m]), 'ci': ci(B[m])} for m in names}}
        for ref in ('simple', 'ridge_core', 'ridge_ext'):
            O[f'within_{c}'][ref] = {}
            for m in names:
                if m == ref: continue
                d = np.array([auc(yc[b], M[m][r, b])-auc(yc[b], M[ref][r, b]) for r, _, _, b in Sc]); h = q*d.std(ddof=1)*cor; O[f'within_{c}'][ref][m] = {'bootstrap': {'est': float(E[m]-E[ref]), 'ci': ci(B[m]-B[ref])}, 'refit': {'est': float(d.mean()), 'ci': [float(d.mean()-h), float(d.mean()+h)]}}
        # Brier gain over predicting the average risk
        av = np.mean((yc-yc.mean())**2); I = [np.repeat(np.arange(len(yc)), w.astype(int)) for w in Ws]; O[f'brier_{c}'] = {m: {'est': float(av-np.mean((M[m]-yc)**2)), 'ci': ci([np.mean((yc[i]-yc.mean())**2)-np.mean((M[m][:, i]-yc[i])**2) for i in I])} for m in names}
    # 3. spread of the same patient's predicted risk over the 10 repeats (smallest version of instability: 80% of training patients shared or more)
    O['spread'] = {m: {'median_range': float(np.median(np.ptp(P[m], 0))), 'p90_range': float(np.percentile(np.ptp(P[m], 0), 90))} for m in ('simple', 'ridge_core', 'rf', 'xgb')}
    json.dump(O, open(RES/'refit.json', 'w'), indent=1); print(json.dumps(O))

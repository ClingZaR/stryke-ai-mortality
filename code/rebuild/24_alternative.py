"""Simulated studies with a model that is truly better, written in the plan before it was run. usage: 24_alternative.py quick | run. Totals only, in Results/alternative.json.
Reference: ridge, trial predictors without severity. Better model: the same plus consciousness. 333 patients with 28 deaths, as under 50."""
import sys, json, time, importlib, warnings; warnings.filterwarnings('ignore')
from common import *
from joblib import Parallel, delayed
from scipy.stats import t as T
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
N = importlib.import_module('01_nested_cv'); ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
def mk(): return Pipeline(N.pre()+[('m', LogisticRegression(C=.03, max_iter=3000))])
def one(n, k, s, B):
    I = importlib.import_module('20_ist_mortality'); X, y = I.X, I.y; C = {'ref': I.NOSEV, 'alt': I.NOSEV+['drowsy', 'unconscious']}; r = np.random.default_rng(SEED+7777*n+s)
    i = np.r_[r.choice(np.flatnonzero(y == 1), k, False), r.choice(np.flatnonzero(y == 0), n-k, False)]; rs = r.choice(np.setdiff1d(np.arange(len(y)), i), 6000, False)
    A, yy, R, yr = X.iloc[i].reset_index(drop=True), y[i], X.iloc[rs], y[rs]; P = {m: np.zeros((10, n)) for m in C}; D, tru = [], []
    for q in range(10):
        for a, b in StratifiedKFold(5, shuffle=True, random_state=s*10+q).split(yy, yy):
            v = {}
            for m in C: f = mk().fit(A[C[m]].iloc[a], yy[a]); P[m][q, b] = f.predict_proba(A[C[m]].iloc[b])[:, 1]; v[m] = (auc(yy[b], P[m][q, b]), auc(yr, f.predict_proba(R[C[m]])[:, 1]) if q == 0 else 0)
            D.append(v['alt'][0]-v['ref'][0])
            if q == 0: tru.append((v['ref'][1], v['alt'][1]))
    D = np.array(D); h = T.ppf(.975, 49)*D.std(ddof=1)*np.sqrt(1/50+.25); pe = lambda m, w: np.mean([auc(yy[w], p[w]) for p in P[m]]); al = np.arange(n); W2 = [w for w in (r.integers(0, n, n) for _ in range(400)) if yy[w].sum() >= 2]
    bt = np.percentile([pe('alt', w)-pe('ref', w) for w in W2], [2.5, 97.5]); z = [pe('ref', al), pe('alt', al), *np.mean(tru, 0), *bt, D.mean()-h, D.mean()+h]
    G = []
    for j in range(B):
        w = r.integers(0, n, n); u = np.unique(w)
        if yy[u].sum() < 5: continue
        v = []
        for a, b in StratifiedKFold(5, shuffle=True, random_state=s*1000+j).split(u, yy[u]):
            tr, te = np.flatnonzero(np.isin(w, u[a])), np.flatnonzero(np.isin(w, u[b])); q = [auc(yy[w][te], mk().fit(A[C[m]].iloc[w[tr]], yy[w][tr]).predict_proba(A[C[m]].iloc[w[te]])[:, 1]) for m in ('ref', 'alt')]; v.append(q[1]-q[0])
        G.append(np.mean(v))
    if B: h = 1.96*np.std(G, ddof=1); z += [D.mean()-h, D.mean()+h]
    return z
if __name__ == '__main__':
    t0 = time.time()
    if sys.argv[1] == 'quick': print(one(333, 28, 0, 3), f'{time.time()-t0:.0f}s'); sys.exit()
    K, KB = 200, 100; J = [(s, 60 if s < KB else 0) for s in range(K)]; NN, DD = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (333, 28); Rr = Parallel(8, batch_size=1)(delayed(one)(NN, DD, s, B) for s, B in J)
    Z = np.array([z[:8] for z in Rr]); Q = np.array([z for z, j in zip(Rr, J) if j[1]]); g = float((Z[:, 3]-Z[:, 2]).mean())
    cov = lambda M, a, b: float(((M[:, a] <= g) & (g <= M[:, b])).mean()); pw = lambda M, a: float((M[:, a] > 0).mean())
    O = {'samples': len(Z), 'samples_whole': len(Q), 'true_auc': {'ref': float(Z[:, 2].mean()), 'alt': float(Z[:, 3].mean())}, 'true_gain': g, 'estimated_gain_mean': float((Z[:, 1]-Z[:, 0]).mean()), 'estimated_gain_range': ci(Z[:, 1]-Z[:, 0]),
         'cover_bootstrap': cov(Z, 4, 5), 'cover_refit': cov(Z, 6, 7), 'cover_whole': cov(Q, 8, 9), 'width_bootstrap': float(np.median(Z[:, 5]-Z[:, 4])), 'width_refit': float(np.median(Z[:, 7]-Z[:, 6])), 'width_whole': float(np.median(Q[:, 9]-Q[:, 8])),
         'power_bootstrap': pw(Z, 4), 'power_refit': pw(Z, 6), 'power_whole': pw(Q, 8), 'power_bootstrap_first100': pw(Z[:KB], 4), 'power_refit_first100': pw(Z[:KB], 6)}
    O['n'], O['deaths'] = NN, DD; json.dump(O, open(RES/('alternative.json' if (NN, DD) == (333, 28) else f'alternative_{NN}_{DD}.json'), 'w'), indent=1); print(json.dumps(O), f'{time.time()-t0:.0f}s')

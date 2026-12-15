"""Added check, written in the plan before it was run: flexible models without the predictors whose times are not recorded.
usage: 23_timing.py quick | run. Aggregates only, in Results/timing.json."""
import sys, json, time, importlib, warnings; warnings.filterwarnings('ignore')
from common import *
from joblib import Parallel, delayed
from scipy.stats import t as T
N = importlib.import_module('01_nested_cv'); W = importlib.import_module('19_whole_process')
UNTIMED = ['troponin', 'chol', 'weight', 'troponin_miss', 'chol_miss']
SETS = {'no_lab': [c for c in EXT if c not in UNTIMED], 'no_lab_bp_inr': [c for c in EXT if c not in UNTIMED+['sbp', 'dbp', 'inr']]}
MODELS = ('ridge_ext', 'rf', 'xgb')
if __name__ == '__main__':
    t0 = time.time(); D = {c: cohort(c) for c in ('main', 'u50')}; S = {c: list(N.splits(D[c][1], 10)) for c in D}
    one = lambda c, n, l, s: W.fit(n, SETS[l], D[c][0], D[c][1], np.arange(len(D[c][1])), s[2], s[3], SEED+100*s[0]+s[1])
    if sys.argv[1] == 'quick':
        p = one('u50', 'rf', 'no_lab', S['u50'][0]); print(np.isfinite(p).all(), f'{time.time()-t0:.0f}s'); sys.exit()
    P = {c: W.allp(c) for c in D}; q = T.ppf(.975, 49)
    cor = {c: np.sqrt(1/50+np.mean([len(b)/len(a) for _, _, a, b in S[c]])) for c in D}; wf = lambda c, M: np.array([auc(D[c][1][b], M[r, b]) for r, _, _, b in S[c]])
    iv = lambda d, c: {'est': float(d.mean()), 'ci': [float(d.mean()-q*d.std(ddof=1)*cor[c]), float(d.mean()+q*d.std(ddof=1)*cor[c])]}
    J = [(c, n, l, s) for c in D for n in MODELS for l in SETS for s in S[c]]
    out = Parallel(8, batch_size=1)(delayed(one)(*j) for j in J); O = {'sets': {l: [c for c in EXT if c not in v] for l, v in SETS.items()}}
    for c in D:
        y = D[c][1]; M = {}
        for n in MODELS:
            for l in SETS:
                A = np.full((10, len(y)), np.nan)
                for (c2, n2, l2, s), p in zip(J, out):
                    if (c2, n2, l2) == (c, n, l): A[s[0], s[3]] = p
                M[n, l] = A
        O[c] = {f'{n}_{l}': {'auc': float(np.mean([auc(y, p) for p in M[n, l]])), 'auc_within': float(wf(c, M[n, l]).mean()),
                 'v_ridge_core': iv(wf(c, M[n, l])-wf(c, P[c]['ridge_core']), c), 'v_ridge_same': iv(wf(c, M[n, l])-wf(c, M['ridge_ext', l]), c),
                 'full_model_v_this': iv(wf(c, P[c][n])-wf(c, M[n, l]), c)} for n in MODELS for l in SETS}
    json.dump(O, open(RES/'timing.json', 'w'), indent=1); print(f'{time.time()-t0:.0f}s', json.dumps({c: {k: (round(v['v_ridge_core']['est'], 3), [round(x, 3) for x in v['v_ridge_core']['ci']], round(v['v_ridge_same']['est'], 3), [round(x, 3) for x in v['v_ridge_same']['ci']]) for k, v in O[c].items()} for c in D}))

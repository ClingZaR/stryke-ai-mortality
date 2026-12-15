"""Added after the main results: what is left if recorded age cannot be trusted? Models without age, all adults. Aggregates only, in Results/noage.json."""
import json, importlib, warnings; warnings.filterwarnings('ignore')
from common import *
from joblib import Parallel, delayed
from scipy.stats import t as T
N = importlib.import_module('01_nested_cv'); base = N.spec
def spec(name):
    c, *r = base(name); return ([x for x in c if x != 'age'], *r)
def go(n, r, k, a, b): N.spec = spec; return N.fold(n, X, y, a, b, SEED+100*r+k)[0]
if __name__ == '__main__':
    X, y, _ = cohort('main'); S = list(N.splits(y, 10)); NM = ('simple', 'ridge_core', 'ridge_ext', 'rf', 'xgb'); J = [(n, *s) for n in NM for s in S]
    R = Parallel(8, batch_size=1)(delayed(go)(*j) for j in J); P = {n: np.full((10, len(y)), np.nan) for n in NM}
    for (n, r, k, a, b), p in zip(J, R): P[n][r, b] = p
    g = np.random.default_rng(SEED); I = [g.integers(0, len(y), len(y)) for _ in range(1000)]; ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    A = lambda n, i: np.mean([auc(y[i], p[i]) for p in P[n]]); B = {n: np.array(Parallel(8)(delayed(A)(n, i) for i in I)) for n in NM}; E = {n: A(n, np.arange(len(y))) for n in NM}
    cor = np.sqrt(1/50+np.mean([len(b)/len(a) for _, _, a, b in S])); q = T.ppf(.975, 49); O = {'auc': {n: {'est': float(E[n]), 'ci': ci(B[n])} for n in NM}, 'gain': {}}
    for ref in ('simple', 'ridge_core'):
        O['gain'][ref] = {}
        for n in NM:
            if n == ref: continue
            d = np.array([auc(y[b], P[n][r, b])-auc(y[b], P[ref][r, b]) for r, _, _, b in S]); h = q*d.std(ddof=1)*cor
            O['gain'][ref][n] = {'pooled': {'est': float(E[n]-E[ref]), 'ci': ci(B[n]-B[ref])}, 'refit': {'est': float(d.mean()), 'ci': [float(d.mean()-h), float(d.mean()+h)]}}
    json.dump(O, open(RES/'noage.json', 'w'), indent=1); print(json.dumps(O))

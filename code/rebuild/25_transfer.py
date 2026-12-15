"""Borrowing from the trial: a death model fitted on the International Stroke Trial, used unchanged and updated in the hospital
with the same folds as the main models. Plan written first (14 Dec 2026). Aggregates only -> Results/transfer.json.
usage: 25_transfer.py run | quick"""
import sys, json, time, importlib, warnings; warnings.filterwarnings('ignore')
from common import *
from scipy.stats import t as T
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
N = importlib.import_module('01_nested_cv'); ci = lambda v: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]
C3 = ['age', 'male', 'sbp']; LAMS = [0.1, 0.3, 1, 3, 10, 30, 100, 300]

d = pd.read_csv(ROOT/'IST_data.csv', encoding='latin1', low_memory=False); d.columns = [c.strip() for c in d.columns]
yi = (pd.to_numeric(d.ID14) == 1).to_numpy().astype(int)
XI = pd.DataFrame({'age': pd.to_numeric(d.AGE), 'male': (d.SEX == 'M')*1., 'sbp': pd.to_numeric(d.RSBP)})
TR = Pipeline(N.pre()+[('m', LogisticRegression(C=1e6, max_iter=3000))]).fit(XI[C3], yi)
lp = lambda A: TR.decision_function(A[C3]); zf = lambda A: TR[:-1].transform(A[C3])

def logit_fit(Z, y, off, pen, lam, it=50):
    """Logistic regression with offset; ridge penalty lam on the columns flagged in pen (intercept column included in Z)."""
    b = np.zeros(Z.shape[1]); P = np.diag(pen*lam)
    b[0] = np.log(y.mean()/(1-y.mean()))-np.mean(off)                     # start at the observed average risk
    def obj(b): e = Z@b+off; return np.sum(y*e-np.logaddexp(0, e))-0.5*b@P@b
    for _ in range(it):
        q = 1/(1+np.exp(-np.clip(Z@b+off, -30, 30))); W = q*(1-q)
        g = Z.T@(y-q)-P@b; H = (Z*W[:, None]).T@Z+P+1e-6*np.eye(len(b)); s = np.linalg.solve(H, g); f0, t = obj(b), 1.
        while obj(b+t*s) < f0-1e-12 and t > 1e-4: t /= 2                      # step halving keeps every step uphill
        b = b+t*s
        if np.abs(t*s).max() < 1e-8: break
    return b
pr = lambda Z, b, off: 1/(1+np.exp(-np.clip(Z@b+off, -30, 30)))
def design(A, kind):
    one, ich, sah, L = np.ones(len(A)), A.ich.to_numpy(), A.sah.to_numpy(), lp(A)
    if kind == 'T1': return np.c_[one, ich, sah], L, np.zeros(3)
    if kind == 'T2': return np.c_[one, ich, sah, L], np.zeros(len(A)), np.zeros(4)
    return np.c_[one, ich, sah, zf(A)], L, np.r_[0, 0, 0, 1, 1, 1.]          # T3: changes to the trial coefficients are penalised

def fold(kind, X, y, a, b, seed):
    if kind == 'T0': return 1/(1+np.exp(-lp(X.iloc[b])))
    if kind == 'L': return Pipeline(N.pre()+[('m', LogisticRegression(C=1e6, max_iter=3000))]).fit(X[C3+['ich', 'sah']].iloc[a], y[a]).predict_proba(X[C3+['ich', 'sah']].iloc[b])[:, 1]
    Za, oa, pen = design(X.iloc[a], kind); Zb, ob, _ = design(X.iloc[b], kind); lam = 0.
    if kind == 'T3':
        ll = []
        for l in LAMS:
            s = 0.
            for i, j in StratifiedKFold(5, shuffle=True, random_state=seed).split(Za, y[a]):
                p = np.clip(pr(Za[j], logit_fit(Za[i], y[a][i], oa[i], pen, l), oa[j]), 1e-6, 1-1e-6); s -= np.sum(y[a][j]*np.log(p)+(1-y[a][j])*np.log(1-p))
            ll.append(s)
        lam = LAMS[int(np.argmin(ll))]
    return pr(Zb, logit_fit(Za, y[a], oa, pen, lam), ob)

def cohort_run(coh, R):
    X, y, _ = cohort(coh); S = list(N.splits(y, R)); z = np.load(PRIV/f'oof_{coh}.npz'); n = len(y)
    P = {k: np.full((R, n), np.nan) for k in ('T0', 'T1', 'T2', 'T3', 'L')}
    for r, k, a, b in S:
        for m in P: P[m][r, b] = fold(m, X, y, a, b, SEED+100*r+k)
    for m in ('prevalence', 'simple', 'ridge_core', 'ridge_ext', 'rf'): P[m] = z[f'p_{m}'][:R]
    g = np.random.default_rng(SEED); I = [i for i in (g.integers(0, n, n) for _ in range(1000)) if 2 <= y[i].sum() < n]
    isch = np.where((X.ich == 0) & (X.sah == 0))[0]
    def stats(i):
        o = {}
        for m in P:
            p = P[m][:, i]; yy = y[i]; c = [cal(yy, p[r]) for r in range(R)]
            o[m] = {'auc': np.mean([auc(yy, p[r]) for r in range(R)]), 'brier': np.mean((p-yy)**2), 'cal_intercept': np.nanmean([x[0] for x in c]), 'cal_slope': np.nanmean([x[1] for x in c]),
                    'mean_pred': float(np.mean(p)), 'll_gain': float(np.mean([np.mean(-yy*np.log(np.clip(P['prevalence'][r, i], 1e-6, 1))-(1-yy)*np.log(np.clip(1-P['prevalence'][r, i], 1e-6, 1))) - np.mean(-yy*np.log(np.clip(p[r], 1e-6, 1))-(1-yy)*np.log(np.clip(1-p[r], 1e-6, 1))) for r in range(R)]))}
        return o
    pt = stats(np.arange(n)); bs = [stats(i) for i in I]
    O = {'n': n, 'deaths': int(y.sum()), 'observed': float(y.mean()), 'models': {m: {k: {'est': float(pt[m][k]), 'ci': ci([b[m][k] for b in bs])} for k in pt[m]} for m in P}, 'gain': {}}
    cor = np.sqrt(1/R+np.mean([len(b)/len(a) for _, _, a, b in S])); q = T.ppf(.975, R*5-1)
    for ref in ('simple', 'ridge_core'):
        O['gain'][ref] = {}
        for m in ('T0', 'T1', 'T2', 'T3', 'L', 'ridge_ext', 'rf'):
            dd = np.array([auc(y[b], P[m][r, b])-auc(y[b], P[ref][r, b]) for r, _, _, b in S]); h = q*dd.std(ddof=1)*cor
            O['gain'][ref][m] = {'bootstrap': {'est': float(pt[m]['auc']-pt[ref]['auc']), 'ci': ci([b[m]['auc']-b[ref]['auc'] for b in bs])}, 'refit': {'est': float(dd.mean()), 'ci': [float(dd.mean()-h), float(dd.mean()+h)]},
                                 'brier': {'est': float(pt[ref]['brier']-pt[m]['brier']), 'ci': ci([b[ref]['brier']-b[m]['brier'] for b in bs])}}
    yi_, gi = y[isch], np.random.default_rng(SEED+1); Ii = [i for i in (gi.integers(0, len(isch), len(isch)) for _ in range(1000)) if yi_[i].sum() >= 2]
    ai = lambda m, i: np.mean([auc(yi_[i], P[m][r, isch][i]) for r in range(R)])
    O['ischaemic'] = {'n': int(len(isch)), 'deaths': int(yi_.sum()), 'auc': {m: {'est': float(ai(m, np.arange(len(isch)))), 'ci': ci([ai(m, i) for i in Ii])} for m in ('T0', 'T1', 'T3', 'L', 'simple', 'ridge_core')},
                      'gain_T1_v_ridge_core': {'est': float(ai('T1', np.arange(len(isch)))-ai('ridge_core', np.arange(len(isch)))), 'ci': ci([ai('T1', i)-ai('ridge_core', i) for i in Ii])}}
    # case mix relatedness: can age, sex and systolic pressure tell trial patients from these patients?
    A = pd.concat([XI[C3], X[C3]], ignore_index=True); m_ = np.r_[np.zeros(len(XI)), np.ones(n)]
    pm = np.zeros(len(A))
    for i, j in StratifiedKFold(5, shuffle=True, random_state=SEED).split(A, m_): pm[j] = Pipeline(N.pre()+[('m', LogisticRegression(max_iter=3000))]).fit(A.iloc[i], m_[i]).predict_proba(A.iloc[j])[:, 1]
    li, lh = lp(XI), lp(X)
    O['case_mix'] = {'membership_auc': float(auc(m_, pm)), 'lp_trial': [float(li.mean()), float(li.std())], 'lp_here': [float(lh.mean()), float(lh.std())],
                     'age_trial': float(XI.age.mean()), 'age_here': float(X.age.mean()), 'trial_risk': float(yi.mean()), 'trial_n': int(len(yi)), 'trial_deaths': int(yi.sum())}
    O['coef_trial'] = dict(zip(C3, map(float, TR[-1].coef_[0])))
    return O

if __name__ == '__main__':
    t0 = time.time(); R = 1 if sys.argv[1] == 'quick' else 10
    if R == 1:
        X, y, _ = cohort('u50'); a, b = next(StratifiedKFold(5, shuffle=True, random_state=SEED).split(y, y))
        for m in ('T0', 'T1', 'T2', 'T3', 'L'): p = fold(m, X, y, a, b, SEED); print(m, np.isfinite(p).all(), f'{time.time()-t0:.1f}s')
        sys.exit()
    O = {c: cohort_run(c, 10) for c in ('main', 'u50')}; O['seconds'] = round(time.time()-t0)
    json.dump(O, open(RES/'transfer.json', 'w'), indent=1); print('saved', O['seconds'], 's')

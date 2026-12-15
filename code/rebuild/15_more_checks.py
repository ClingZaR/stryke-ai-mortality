"""Further checks added after the results were seen. Uses saved out-of-fold predictions. Aggregates only, no group under 5. Writes Results/more.json."""
import json, importlib, warnings; warnings.filterwarnings('ignore')
from common import *
from common import _s, _id
import openpyxl
from scipy.stats import t as T
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
N = importlib.import_module('01_nested_cv'); O = {}; ci = lambda v: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]
def preds(c):
    M = {}
    for f in (f'oof_{c}', f'oof_checks_{c}'):
        if (PRIV/f'{f}.npz').exists(): z = np.load(PRIV/f'{f}.npz'); M |= {k[2:]: z[k] for k in z.files if k.startswith('p_')}
    M['tabpfn'] = np.load(PRIV/f'oof_tabpfn_{c}.npz')['p']; return M
def boots(y, B=1000):
    g = np.random.default_rng(SEED); return [i for i in (g.integers(0, len(y), len(y)) for _ in range(B)) if 2 <= y[i].sum() < len(y)]
A = lambda y, P, i: np.mean([auc(y[i], p[i]) for p in P])
def est(y, P, I): return {'est': float(A(y, P, np.arange(len(y)))), 'ci': ci([A(y, P, i) for i in I])}
def gain(y, P, Q, I): a = np.arange(len(y)); return {'est': float(A(y, P, a)-A(y, Q, a)), 'ci': ci([A(y, P, i)-A(y, Q, i) for i in I])}
nb = lambda y, P, t, i: np.mean([((p[i] >= t) & (y[i] == 1)).mean()-((p[i] >= t) & (y[i] == 0)).mean()*t/(1-t) for p in P])

# 1. models trained on all adults, judged within age groups and broad regions of origin
X, y, m = cohort('main'); P = preds('main'); young = (X.age < 50).to_numpy(); sa = (m.nat == 'south asia').to_numpy(); O['within'] = {}
for g, q in (('under_50', young), ('50_and_over', ~young), ('south_asia', sa), ('other_regions', ~sa)):
    yy = y[q]; I = boots(yy); O['within'][g] = {'n': int(q.sum()), 'deaths': int(yy.sum()), 'observed': float(yy.mean()), 'brier_average': float(np.mean((yy-y.mean())**2)),
        **{k: {'auc': est(yy, P[k][:, q], I), 'mean_predicted': float(P[k][:, q].mean()), 'brier': float(np.mean((P[k][:, q]-yy)**2))} for k in ('simple', 'ridge_core', 'rf')}}
# 2. what age and stroke type add on their own
def cv(c, cols):
    X, y, _ = cohort(c); Z = np.full((10, len(y)), np.nan)
    for r, k, a, b in N.splits(y, 10): Z[r, b] = make_pipeline(StandardScaler(), LogisticRegression(C=1e6)).fit(X[cols].iloc[a], y[a]).predict_proba(X[cols].iloc[b])[:, 1]
    return Z
I = boots(y); O['parts'] = {k: est(y, cv('main', v), I) for k, v in (('age_only', ['age']), ('type_only', ['ich', 'sah']))}
# 3. under 50: flexible models against ridge with the same predictors and against the simple model, allowing for refitting
Xu, yu, mu = cohort('u50'); U = preds('u50'); S = list(N.splits(yu, 10)); cor = np.sqrt(1/len(S)+np.mean([len(b)/len(a) for _, _, a, b in S])); q975 = T.ppf(.975, len(S)-1); O['u50_gain'] = {}
def refit(a, b): d = np.array([auc(yu[k], U[a][r, k])-auc(yu[k], U[b][r, k]) for r, _, _, k in S]); e, s = d.mean(), d.std(ddof=1)*cor; return {'est': float(e), 'ci': [float(e-q975*s), float(e+q975*s)]}
Iu = boots(yu)
for ref in ('simple', 'ridge_ext', 'ridge_core'): O['u50_gain'][ref] = {k: {'pooled': gain(yu, U[k], U[ref], Iu), 'refit': refit(k, ref)} for k in ('rf', 'xgb', 'tabpfn')}
# 4. is the smaller gain in checked patients more than chance? same predictions, checked v unchecked, and random removal of as many patients and deaths
tr = mu.inraw.to_numpy(); sah = (Xu.sah == 1).to_numpy(); O['u50_checked'] = {}
for g, q in (('checked', tr), ('unchecked', ~tr), ('without_sah', ~sah)):
    if yu[q].sum() >= 5: O['u50_checked'][g] = {'n': int(q.sum()), 'deaths': int(yu[q].sum()), 'gain': gain(yu[q], U['rf'][:, q], U['ridge_core'][:, q], boots(yu[q])), 'ridge': float(A(yu, U['ridge_core'], np.where(q)[0])), 'rf': float(A(yu, U['rf'], np.where(q)[0]))}
rng = np.random.default_rng(SEED); nd, nn = int(yu[~tr].sum()), int((1-yu[~tr]).sum()); a = np.arange(len(yu)); R = []
for _ in range(1000): drop = np.r_[rng.choice(a[yu == 1], nd, False), rng.choice(a[yu == 0], nn, False)]; i = np.setdiff1d(a, drop); R.append(A(yu, U['rf'], i)-A(yu, U['ridge_core'], i))
O['u50_checked']['random_removal'] = {'range95': ci(R), 'share_at_or_below_checked': float(np.mean(np.array(R) <= O['u50_checked']['checked']['gain']['est']))}
# 5. net benefit against flagging no one
O['net_benefit'] = {c: {k: {f'{t:.2f}': {'est': float(nb(yy, M[k], t, np.arange(len(yy)))), 'ci': ci([nb(yy, M[k], t, i) for i in II])} for t in (.05, .10, .15, .20, .25, .30)} for k in ('simple', 'ridge_core', 'rf')} for c, yy, M, II in (('main', y, P, I), ('u50', yu, U, Iu))}
# 6. description by stroke type and by source, with small counts hidden
TY = {'isch': ((X.ich == 0) & (X.sah == 0)).to_numpy(), 'ich': (X.ich == 1).to_numpy(), 'sah': (X.sah == 1).to_numpy()}; inr = m.inraw.to_numpy()
iq = lambda v: [float(x) for x in np.nanpercentile(v.dropna(), [50, 25, 75])]
O['by_type'] = {k: {'n': int(q.sum()), 'deaths': int(y[q].sum()), 'age': iq(X.age[q]), 'sbp': iq(X.sbp[q]), 'glucose': iq(X.glucose[q])} for k, q in TY.items()}
O['by_source'] = {s: {'n': int(g.sum()), 'deaths': int(y[g].sum()), 'age': iq(X.age[g]), 'under_50': int((g & young).sum()), 'sah': int((TY['sah'] & g).sum())} for s, g in (('checked', inr), ('unchecked', ~inr))}
# 7. recorded age in the raw files against the cleaned file
d = pd.read_csv(ROOT/'clean_data.csv', encoding='utf-8-sig'); d.columns = [c.strip() for c in d.columns]; d['i'] = d.CMRN.map(_id); cl = d.drop_duplicates('i').set_index('i').Age; same, seen = {}, set()
for f in ('data_1.xlsx', 'data_2.xlsx', 'data_3.xlsx'):
    rs = list(openpyxl.load_workbook(ROOT/f, read_only=True, data_only=True).worksheets[0].iter_rows(values_only=True)); h = [' '.join(_s(c).split()) for c in rs[0]]; a_, b_ = h.index('CMRN'), h.index('Age')
    for r in (x for x in rs[1:] if len(x) > max(a_, b_)):
        i = _id(r[a_])
        if i in cl.index and r[b_] is not None: seen.add(i); same[i] = same.get(i, True) and float(r[b_]) == float(cl[i])
O['over_50_mostly_haemorrhage'] = bool((~TY['isch'] & ~young).sum()/(~young).sum() > .9); O['age_check'] = {'patients': len(seen), 'same': int(sum(same.values()))}; O['min_age_18'] = bool((X.age >= 18).all())
json.dump(O, open(RES/'more.json', 'w'), indent=1); print(json.dumps(O, indent=None, default=str).replace('}, "', '},\n "'))

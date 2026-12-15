"""Reference model without age, fitted on all patients of the source cohort. Saves only the formula (no patient values) and missing shares."""
import json, importlib, warnings; warnings.filterwarnings('ignore')
from common import *
from sklearn.model_selection import GridSearchCV, StratifiedKFold
N = importlib.import_module('01_nested_cv'); M = importlib.import_module('27_no_age_main'); X, y, _ = cohort('source')
g = GridSearchCV(M.spec('ridge_core')[1], N.C, scoring='neg_log_loss', cv=StratifiedKFold(5, shuffle=True, random_state=SEED)).fit(X[CORE_NA], y); b = g.best_estimator_
w, imp, sc, m = b[0], b[1], b[2], b[3]; beta = m.coef_[0]/sc.scale_; a = float(m.intercept_[0]-(m.coef_[0]*sc.mean_/sc.scale_).sum())
r = lambda c, v: round(float(v), 0 if c in ('sbp', 'dbp') else 2)
D = {'penalty_C': float(g.best_params_['m__C']), 'intercept': a, 'predictors': {c: {'coef': float(beta[i]), 'low': r(c, w.lo_[i]), 'high': r(c, w.hi_[i]), 'median': r(c, imp.statistics_[i])} for i, c in enumerate(CORE_NA)}}
Z = X[CORE_NA].copy()
for c in CORE_NA: q = D['predictors'][c]; Z[c] = Z[c].clip(q['low'], q['high']).fillna(q['median'])
p = 1/(1+np.exp(-(a+(Z*[D['predictors'][c]['coef'] for c in CORE_NA]).sum(axis=1)))); D['largest_gap_formula_vs_model'] = float(np.abs(p-b.predict_proba(X[CORE_NA])[:, 1]).max())
T = M.spec('type')[1].fit(X[['ich', 'sah']], y); D['type_model'] = {'risk_isch': float(T.predict_proba(np.array([[0, 0]]))[0, 1]), 'risk_ich': float(T.predict_proba(np.array([[1, 0]]))[0, 1]), 'risk_sah': float(T.predict_proba(np.array([[0, 1]]))[0, 1])}
D['missing'] = {c: float(X[c].isna().mean()) for c in M.PLUS if not c.endswith('_miss') and not c.startswith('ecg')} | {'ecg': float(X.ecg_miss.mean())}
json.dump(D, open(RES/'final_noage.json', 'w'), indent=1); print(json.dumps(D)[:1500])

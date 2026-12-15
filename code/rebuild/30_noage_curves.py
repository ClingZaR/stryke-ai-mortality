"""Calibration curves and decision curves without age, from the saved out-of-fold predictions (source cohort). Aggregates only -> Results/noage_curves.json"""
import json; from common import *
from statsmodels.nonparametric.smoothers_lowess import lowess
X, y, m = cohort('source'); n = len(y); P = {}
for f in ('', 'resamp_', 'tabpfn_', 'tabicl_'):
    z = np.load(PRIV/f'oof_noage_{f}source.npz'); P.update({k[2:]: z[k] for k in z.files if k.startswith('p_')})
T = [round(t, 2) for t in np.arange(.05, .41, .01)]; O = {'calibration_curve': {}, 'net_benefit': {}, 'thresholds': T}
for k in ('ridge_core', 'ridge_core_smote', 'ridge_core_weight', 'rf_ext', 'rf_ext_smote', 'tabicl_ext'):
    q = P[k].mean(0); g = np.linspace(np.quantile(q, .05), np.quantile(q, .95), 40)
    O['calibration_curve'][k] = {'x': g.tolist(), 'y': np.clip(lowess(y, q, frac=.75, it=0, xvals=g), 0, 1).tolist(), 'mean_pred': float(P[k].mean())}
def nb(p, yy, t): return float(np.mean([((p[r] >= t) & (yy == 1)).sum()/len(yy)-((p[r] >= t) & (yy == 0)).sum()/len(yy)*t/(1-t) for r in range(p.shape[0])]))
g = np.random.default_rng(SEED); I = [g.integers(0, n, n) for _ in range(500)]
for k in ('type', 'ridge_core', 'ridge_ext', 'ridge_core_smote', 'tabicl_ext'):
    e = [nb(P[k], y, t) for t in T]; b = np.array([[nb(P[k][:, i], y[i], t) for t in T] for i in I])
    O['net_benefit'][k] = {'est': e, 'low': np.percentile(b, 2.5, 0).tolist(), 'high': np.percentile(b, 97.5, 0).tolist()}
O['treat_all'] = [float(y.mean()-(1-y.mean())*t/(1-t)) for t in T]
O['nb10'] = {k: {'est': O['net_benefit'][k]['est'][T.index(.1)], 'ci': [O['net_benefit'][k]['low'][T.index(.1)], O['net_benefit'][k]['high'][T.index(.1)]]} for k in O['net_benefit']}
O['nb15'] = {k: {'est': O['net_benefit'][k]['est'][T.index(.15)], 'ci': [O['net_benefit'][k]['low'][T.index(.15)], O['net_benefit'][k]['high'][T.index(.15)]]} for k in O['net_benefit']}
O['treat_all_10'] = O['treat_all'][T.index(.1)]; O['treat_all_15'] = O['treat_all'][T.index(.15)]
json.dump(O, open(RES/'noage_curves.json', 'w'), indent=1)
print({k: round(v['mean_pred'], 3) for k, v in O['calibration_curve'].items()}, 'observed', round(y.mean(), 3))
print('nb10', {k: [round(v['est'], 3)]+[round(x, 3) for x in v['ci']] for k, v in O['nb10'].items()}, 'all', round(O['treat_all_10'], 3))
print('nb15', {k: [round(v['est'], 3)]+[round(x, 3) for x in v['ci']] for k, v in O['nb15'].items()}, 'all', round(O['treat_all_15'], 3))

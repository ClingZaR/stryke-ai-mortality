"""Temporal check without age: train on admissions 2016 to 2020, test on 2021 onwards. Plan written first (14 Dec 2026).
Also the sample size criteria for the models without age. usage: 28_temporal.py run. Aggregates only -> Results/temporal.json"""
import os, sys, json, importlib, warnings; warnings.filterwarnings('ignore')
from common import *
from sklearn.model_selection import StratifiedKFold
N = importlib.import_module('01_nested_cv'); M = importlib.import_module('27_no_age_main')
ci = lambda v: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]
def riley(p, phi, f):   # Riley et al. 2020, binary outcome; f = assumed share of the maximum Cox-Snell R2
    mx = 1-(phi**phi*(1-phi)**(1-phi))**2; r2 = f*mx; s2 = r2/(r2+.05*mx)
    return int(np.ceil(max(p/((.9-1)*np.log(1-r2/.9)), p/((s2-1)*np.log(1-r2/s2)), (1.96/.05)**2*phi*(1-phi))))
if __name__ == '__main__':
    X, y, m = cohort('source'); yr = m.year.to_numpy(); tr = np.where(yr <= 2020)[0]; te = np.where(yr >= 2021)[0]
    O = {'train': {'n': int(len(tr)), 'deaths': int(y[tr].sum())}, 'test': {'n': int(len(te)), 'deaths': int(y[te].sum())}, 'no_year': int(np.isnan(yr).sum())}
    P = {}
    for nm in ('type', 'ridge_core', 'ridge_ext', 'rf_ext', 'xgb_ext'): P[nm] = M.go(nm, X, y, tr, te, SEED)[0]
    os.environ['TABPFN_DISABLE_TELEMETRY'] = '1'; os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    from tabpfn import TabPFNClassifier; from tabpfn.constants import ModelVersion
    import socket
    def _blocked(*a, **k): raise OSError('network blocked while hospital data is loaded')
    socket.socket.connect = _blocked; socket.socket.connect_ex = _blocked; socket.create_connection = _blocked
    A = X[M.EXT_NA].to_numpy(float); P['tabpfn_ext'] = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device='cuda', random_state=SEED).fit(A[tr], y[tr]).predict_proba(A[te])[:, 1]
    yt = y[te]; g = np.random.default_rng(SEED); I = [i for i in (g.integers(0, len(te), len(te)) for _ in range(2000)) if 2 <= yt[i].sum() < len(te)]
    O['models'] = {}
    for nm, p in P.items():
        a, b = cal(yt, p)
        O['models'][nm] = {'auc': {'est': float(auc(yt, p)), 'ci': ci([auc(yt[i], p[i]) for i in I])}, 'mean_pred': float(p.mean()), 'cal_slope': float(b), 'cal_intercept': float(a),
                           'brier_gain': {'est': float(np.mean((y[tr].mean()-yt)**2)-np.mean((p-yt)**2)), 'ci': ci([np.mean((y[tr].mean()-yt[i])**2)-np.mean((p[i]-yt[i])**2) for i in I])}}
        if nm != 'ridge_core': O['models'][nm]['gain_v_ridge_core'] = {'est': float(auc(yt, p)-auc(yt, P['ridge_core'])), 'ci': ci([auc(yt[i], p[i])-auc(yt[i], P['ridge_core'][i]) for i in I])}
    O['observed_test'] = float(yt.mean())
    phi = y.mean(); O['sample_size'] = {f'{k}_params_f{int(f*100)}': riley(k, phi, f) for k in (2, 9, 20) for f in (.15, .3)}; O['sample_size']['n'] = int(len(y)); O['sample_size']['deaths'] = int(y.sum())
    json.dump(O, open(RES/'temporal.json', 'w'), indent=1); print(json.dumps(O, indent=0)[:3000])

"""Trial checks added after the main results were seen: effect by baseline risk, a regression with interactions, quarter contrasts, detectable spread, heparin dose, missing outcomes."""
import json, warnings; warnings.filterwarnings('ignore')
from common import *
import statsmodels.api as sm
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, GridSearchCV
from econml.grf import CausalForest
d = pd.read_csv(ROOT/'IST_data.csv', encoding='latin1', low_memory=False); d.columns = [c.strip() for c in d.columns]
A = {'aspirin': (d.RXASP == 'Y').to_numpy()*1., 'heparin': (d.RXHEP != 'N').to_numpy()*1.}
occ = pd.to_numeric(d.OCCODE).to_numpy(); kn = np.isin(occ, [1,2,3,4]); Y = {'death_6m': (occ == 1)*1., 'dead_or_dependent_6m': np.isin(occ, [1,2])*1.}; age = pd.to_numeric(d.AGE).to_numpy(float)
X = pd.DataFrame({'age':age,'male':(d.SEX=='M')*1.,'delay':pd.to_numeric(d.RDELAY),'sbp':pd.to_numeric(d.RSBP),'drowsy':(d.RCONSC=='D')*1.,'uncon':(d.RCONSC=='U')*1.,'af':(d.RATRIAL=='Y')*1.,'af_miss':(~d.RATRIAL.isin(['Y','N']))*1.,'sleep':(d.RSLEEP=='Y')*1.,'ct':(d.RCT=='Y')*1.,'infarct':(d.RVISINF=='Y')*1.,'prior_hep':(d.RHEP24=='Y')*1.,'prior_asp':(d.RASP3=='Y')*1.})
for i in range(1,9): X[f'def{i}'] = (d[f'RDEF{i}']=='Y')*1.
for t in ('TACS','LACS','POCS','OTH'): X[t] = (d.STYPE==t)*1.
X = X.fillna(X.median()).to_numpy(float)[kn]; age = age[kn]; Y = {k: v[kn] for k, v in Y.items()}; W = {k: v[kn] for k, v in A.items()}; n = len(age)
O = {'n_6m': int(n), 'n_6m_under_55': int((age < 55).sum()), 'missing_6m': int((~kn).sum()), 'deaths_6m_under_55': int(Y['death_6m'][age < 55].sum())}

def one(a, o, seed):
    y, w = Y[o], W[a]; Q = np.c_[X, W['heparin' if a == 'aspirin' else 'aspirin']]; m1, m0, risk = np.zeros((3, n)); fold = np.zeros(n, int); tau = {k: np.zeros(n) for k in ('t_learner', 'causal_forest', 'interaction_logit')}
    mk = lambda: HGB(max_iter=150, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=100, l2_regularization=5, random_state=seed); lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    for kf, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(Q)):
        fold[te] = kf
        a1, a0 = tr[w[tr] == 1], tr[w[tr] == 0]; m1[te] = mk().fit(Q[a1], y[a1]).predict_proba(Q[te])[:,1]; m0[te] = mk().fit(Q[a0], y[a0]).predict_proba(Q[te])[:,1]; tau['t_learner'][te] = m1[te]-m0[te]
        tau['causal_forest'][te] = CausalForest(500, min_samples_leaf=50, max_samples=.3, honest=True, inference=False, random_state=seed, n_jobs=1).fit(Q[tr], w[tr], y[tr]).predict(Q[te]).ravel()
        s = StandardScaler().fit(Q[tr]); D = lambda q, t: np.c_[s.transform(q), t, s.transform(q)*t[:, None]]
        g = GridSearchCV(LogisticRegression(max_iter=3000), {'C': [.0003, .001, .003, .01, .03, .1, 1]}, scoring='neg_log_loss', cv=5).fit(D(Q[tr], w[tr]-.5), y[tr]); h = np.full(len(te), .5); tau['interaction_logit'][te] = g.predict_proba(D(Q[te], h))[:,1]-g.predict_proba(D(Q[te], -h))[:,1]
        risk[te] = lr().fit(Q[tr], y[tr]).predict_proba(Q[te])[:,1]   # baseline risk, blind to the treatment under study
    ps = m1-m0+w*(y-m1)/.5-(1-w)*(y-m0)/.5; r = {'sd_score': float(ps.std()), 'sd_score_55': float(ps[age < 55].std())}
    for g, q in (('all', age > 0), ('under_55', age < 55)):
        s = ps[q]
        for me, t in tau.items():
            t = t[q]; f = sm.OLS(s, sm.add_constant(t-t.mean())).fit(cov_type='HC1'); qt = (-t).argsort().argsort()*4//len(t); hi, lo = -s[qt == 3], -s[qt == 0]; e = hi.mean()-lo.mean(); se = np.sqrt(hi.var()/len(hi)+lo.var()/len(lo))
            od = np.argsort(t); u = -s[od]; u = u-u.mean(); nn = len(u); wt = np.sum(1/np.arange(1, nn+1))-np.r_[0, np.cumsum(1/np.arange(1, nn))]; au = (u*wt).mean(); sa = (u*(wt-wt.mean())).std()/np.sqrt(nn)
            c = lambda v: v-np.array([v[fold[q] == j].mean() for j in range(5)])[fold[q]]; ff = sm.OLS(c(s), c(t)).fit(cov_type='HC1')   # the same slope inside folds, with stricter limits for repeated splitting
            lo_, hi_ = ff.conf_int(.05)[0]; l2, h2 = ff.conf_int(.025)[0]
            qf = np.zeros(len(t), int)
            for j in range(5): i = fold[q] == j; qf[i] = (-t[i]).argsort().argsort()*4//i.sum()
            sc = c(s); H_, L_ = -sc[qf == 3], -sc[qf == 0]; e2 = H_.mean()-L_.mean(); se2 = np.sqrt(H_.var()/len(H_)+L_.var()/len(L_))
            r[f'{g}|{me}'] = {'slope_in_fold': [float(ff.params[0]), float(lo_), float(hi_)], 'slope_in_fold_strict': [float(ff.params[0]), float(l2), float(h2)], 'most_minus_least_in_fold': [float(e2), float(e2-1.96*se2), float(e2+1.96*se2)], 'slope': [float(f.params[1]), *map(float, f.conf_int()[1])], 'autoc': [float(au), float(au-1.96*sa), float(au+1.96*sa)], 'most_minus_least': [float(e), float(e-1.96*se), float(e+1.96*se)]}
        k = risk[q]; qt = k.argsort().argsort()*4//len(k); rows = []
        for j in range(4):
            i = qt == j; p1, p0 = y[q][i & (w[q] == 1)], y[q][i & (w[q] == 0)]; rd = p1.mean()-p0.mean(); se = np.sqrt(p1.var()/len(p1)+p0.var()/len(p0)); rows.append([float(k[i].mean()), float(rd), float(rd-1.96*se), float(rd+1.96*se)])
        z = np.log(k/(1-k)); z = (z-z.mean())/z.std(); f = sm.OLS(s, sm.add_constant(z)).fit(cov_type='HC1'); r[f'{g}|risk'] = {'quarters': rows, 'effect_per_sd_of_risk': [float(f.params[1]), *map(float, f.conf_int()[1])]}
    return r
jobs = [(a, o, SEED+s) for a in A for o in Y for s in range(5)]; R = Parallel(8)(delayed(one)(*j) for j in jobs); med = lambda L: np.median(np.array(L), 0).tolist(); O['individual'] = {}
for a in A:
    for o in Y:
        z = [r for j, r in zip(jobs, R) if j[:2] == (a, o)]; v = O['individual'][f'{a}|{o}'] = {g: {k: {q: med([x[f'{g}|{k}'][q] for x in z]) for q in z[0][f'{g}|{k}']} for k in ('t_learner', 'causal_forest', 'interaction_logit', 'risk')} for g in ('all', 'under_55')}
        # smallest true spread (standard deviation of individual effects) that even a perfect ranking would detect with 80% power
        v['detectable_sd'] = float(2.8*np.median([x['sd_score'] for x in z])/np.sqrt(n)); v['detectable_sd_under_55'] = float(2.8*np.median([x['sd_score_55'] for x in z])/np.sqrt((age < 55).sum()))
# heparin dose, and the two extreme assumptions for missing six-month outcomes
dose = d.RXHEP.to_numpy()[kn]; O['heparin_dose'] = {}
for nm, q in (('low', dose == 'L'), ('medium', np.isin(dose, ['M', 'H']))):
    y = Y['death_6m']; p1, p0 = y[q], y[dose == 'N']; rd = p1.mean()-p0.mean(); se = np.sqrt(p1.var()/len(p1)+p0.var()/len(p0)); O['heparin_dose'][nm] = {'n': int(q.sum()), 'rd': float(rd), 'rd_ci': [float(rd-1.96*se), float(rd+1.96*se)]}
dead = (occ == 1)*1.; O['missing_bounds'] = {}
for a, w in A.items():
    f = lambda t, c: float(np.where(kn, dead, t)[w == 1].mean()-np.where(kn, dead, c)[w == 0].mean()); O['missing_bounds'][a] = [f(0, 1), f(1, 0)]
O['risk_rows'] = {k: [x[1:] for x in v['all']['risk']['quarters']] for k, v in O['individual'].items()}
O['missing_points'] = {k: [round(100*x, 1) for x in v] for k, v in O['missing_bounds'].items()}
for v in O['individual'].values():
    for g in ('all', 'under_55'):
        for m in v[g].values():
            for k in ('slope_in_fold', 'slope_in_fold_strict'):
                if k in m: m[k+'_lim'] = m[k][1:]
json.dump(O, open(RES/'ist_checks.json', 'w'), indent=1); r3 = lambda v: [round(x, 3) for x in v]
for k, v in O['individual'].items():
    print('\n', k, 'detectable sd', round(v['detectable_sd'], 4), 'u55', round(v['detectable_sd_under_55'], 4))
    for g in ('all', 'under_55'):
        for me in ('t_learner', 'causal_forest', 'interaction_logit'): print(g, me, {q: r3(x) for q, x in v[g][me].items()})
        print(g, 'risk', r3(v[g]['risk']['effect_per_sd_of_risk']), [r3(x) for x in v[g]['risk']['quarters']])
print({k: O[k] for k in O if k != 'individual'})

"""Patients in the main analysis (the source cohort as published) and how our file matches the source paper's Tables 1 and 2.
Published values are copied from Siddiq et al., PLoS One 2026;21(8):e0355300, Tables 1 and 2. Aggregates only -> Results/source_match.json"""
import json; from common import *
X, y, m = cohort('source'); n = len(y)
G = {'all': np.ones(n, bool), 'isch': ((X.ich == 0) & (X.sah == 0)).to_numpy(), 'ich': (X.ich == 1).to_numpy(), 'sah': (X.sah == 1).to_numpy()}
PUB = {'age': {'all': [39.99, 7.24], 'isch': [38.57, 7.58], 'ich': [42.57, 6.26], 'sah': [40.03, 8.43]},
       'sbp': {'all': [156.80, 35.13], 'isch': [157.01, 33.93], 'ich': [161.38, 40.88], 'sah': [150.88, 28.31]},
       'dbp': {'all': [93.60, 22.54], 'isch': [94.49, 22.67], 'ich': [96.24, 25.40], 'sah': [88.53, 17.55]},
       'bmi': {'all': [27.26, 5.01], 'isch': [27.77, 4.86], 'ich': [26.35, 4.51], 'sah': [27.68, 5.75]},
       'n': {'all': 419, 'isch': 210, 'ich': 114, 'sah': 95}, 'male': {'all': 328, 'isch': 179, 'ich': 77, 'sah': 72},
       'deaths': {'all': [53, 418], 'isch': [16, 210], 'ich': [25, 114], 'sah': [12, 94]}}
ms = lambda v: [float(np.nanmean(v)), float(np.nanstd(v, ddof=1))]
O = {'n': n, 'deaths': int(y.sum()), 'rate': float(y.mean()), 'published': PUB, 'ours': {}}
for c in ('age', 'sbp', 'dbp', 'bmi'): O['ours'][c] = {g: ms(X[c][k]) for g, k in G.items()}
O['ours']['n'] = {g: int(k.sum()) for g, k in G.items()}; O['ours']['male'] = {g: int(X.male[k].sum()) for g, k in G.items()}
O['ours']['deaths'] = {g: [int(y[k].sum()), int(k.sum())] for g, k in G.items()}
O['ours']['age_50_plus'] = int((X.age >= 50).sum()); O['ours']['age_max_band'] = '90 or over' if X.age.max() >= 90 else 'under 90'
O['age_gap'] = {g: O['ours']['age'][g][0]-PUB['age'][g][0] for g in G}
O['sbp_gap_max'] = float(max(abs(O['ours']['sbp'][g][0]-PUB['sbp'][g][0]) for g in G)); O['dbp_gap_max'] = float(max(abs(O['ours']['dbp'][g][0]-PUB['dbp'][g][0]) for g in G))
O['bmi_gap_max'] = float(max(abs(O['ours']['bmi'][g][0]-PUB['bmi'][g][0]) for g in G))
O['type'] = {g: {'n': int(k.sum()), 'deaths': int(y[k].sum()), 'rate': float(y[k].mean())} for g, k in G.items() if g != 'all'}
O['trauma_label'] = int(m.nonstroke_trauma.sum()) if 'nonstroke_trauma' in m else int((m.typed & m.nonstroke).sum())
h = lambda a, b: [int(a), int(b)]
for c in ('male', 'htn', 'dm', 'af', 'prev_tia'): O[c] = {g: h(X[c][k].sum(), X[c][k].notna().sum()) for g, k in (('all', y >= 0), ('alive', y == 0), ('dead', y == 1))}
for c in ('sbp', 'dbp', 'glucose', 'inr', 'bmi'): O[c] = {g: [float(q) for q in X[c][k].quantile([.5, .25, .75])] for g, k in (('all', y >= 0), ('alive', y == 0), ('dead', y == 1))} | {'missing': float(X[c].isna().mean())}
O['year'] = {'2016_2020': h(((m.year <= 2020)).sum(), 0)[0], '2021_on': int((m.year >= 2021).sum()), 'missing': int(m.year.isna().sum())}
json.dump(O, open(RES/'source_match.json', 'w'), indent=1)
for c in ('age', 'sbp', 'dbp', 'bmi'): print(c, {g: (round(O['ours'][c][g][0], 2), round(O['ours'][c][g][1], 2), PUB[c][g]) for g in G})
print('n', O['ours']['n'], 'male', O['ours']['male'], 'deaths', O['ours']['deaths'], 'trauma', O['trauma_label'], 'year', O['year'])

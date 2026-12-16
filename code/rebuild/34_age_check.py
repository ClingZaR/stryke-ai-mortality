"""Which records in our file give the published overall age (39.99, SD 7.24)? Aggregates only -> Results/age_check.json"""
import json; from common import *
from common import _id
d = pd.read_csv(ROOT/'clean_data.csv', encoding='utf-8-sig'); d.columns = [c.strip() for c in d.columns]
d['_id'] = d['CMRN'].map(_id); u = d.drop_duplicates('_id'); a = pd.to_numeric(u.Age, errors='coerce'); t = u[T].notna(); k = a < 50
O = {'n': int(k.sum()), 'mean': float(a[k].mean()), 'sd': float(a[k].std()), 'sd_population': float(a[k].std(ddof=0)), 'untyped': int((k & ~t).sum()),
     'typed': {'n': int((k & t).sum()), 'mean': float(a[k & t].mean()), 'sd': float(a[k & t].std())}}
P = json.load(open(RES/'source_match.json'))['published']; n, m, s = (np.array([P[q][g] if q == 'n' else P['age'][g][i] for g in ('isch', 'ich', 'sah')], float) for q, i in (('n', 0), ('age', 0), ('age', 1)))
mu = (n*m).sum()/n.sum(); O['published_types'] = {'mean': float(mu), 'sd': float(np.sqrt((((n-1)*s**2).sum()+(n*(m-mu)**2).sum())/(n.sum()-1)))}
X, y, _ = cohort('source'); v = (X.age < 50).to_numpy(); O['cohort'] = {'under_50': int(v.sum()), 'share_under_50': float(v.mean()), 'share_50_plus': float((~v).mean()), 'deaths_under_50': int(y[v].sum()), 'deaths_50_plus': int(y[~v].sum())}
json.dump(O, open(RES/'age_check.json', 'w'), indent=1); print(O)

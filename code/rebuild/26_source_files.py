"""Where the records outside the source paper's stated criteria (age under 50, no traumatic bleeding) come from in the files we received.
Counts only -> Results/source_files.json. usage: 26_source_files.py"""
import json, openpyxl
from common import *
s = lambda x: '' if x is None else str(x).strip()
O = {'files': {}}
for f in ('data_1.xlsx', 'data_2.xlsx', 'data_3.xlsx'):
    rs = list(openpyxl.load_workbook(ROOT/f, read_only=True, data_only=True).worksheets[0].iter_rows(values_only=True)); h = [' '.join(s(c).split()).lower() for c in rs[0]]
    ai, ti = h.index('age'), [i for i, c in enumerate(h) if c.startswith('type of stroke')][0]; ages, n, haem, o50, trauma = [], 0, 0, 0, 0
    for r in rs[1:]:
        r = list(r)+[None]*len(h)
        if not any(x is not None for x in r[:len(h)]): continue
        n += 1; t = s(r[ti]).lower()
        try: a = float(r[ai]); ages.append(a); o50 += a >= 50
        except (TypeError, ValueError): pass
        haem += t.startswith('hemorrhagic'); trauma += 'trauma' in t
    O['files'][f] = {'rows': n, 'age_min': min(ages), 'age_max': max(ages), 'aged_50_plus': int(o50), 'haemorrhagic_label': int(haem), 'trauma_label': int(trauma)}
X, m = load(); typed, o, raw = m.typed.to_numpy(), (X.age >= 50).to_numpy(), m.inraw.to_numpy()
sah = (X.sah == 1).to_numpy(); ich = (X.ich == 1).to_numpy()
O['typed'] = int(typed.sum()); O['typed_50_plus'] = int((typed & o).sum())
O['typed_50_plus_from_haem_file_or_sah'] = int((typed & o & ((raw & ich) | sah)).sum())
O['typed_trauma_label'] = int((typed & m.nonstroke.to_numpy()).sum()); O['typed_trauma_label_ich'] = int((typed & m.nonstroke.to_numpy() & ich).sum())
O['typed_50_plus_haemorrhage'] = int((typed & o & (ich | sah)).sum())
# the source paper's criteria applied to our file, one step at a time (records with a stroke type and an outcome)
k = typed.copy(); y = m.y.to_numpy(); F = [('start', k.copy())]
for name, drop in (('aged_50_plus', o), ('trauma_tia_or_no_stroke', m.nonstroke.to_numpy()), ('mostly_missing', m.mostly_missing.to_numpy()), ('uncertain_diagnosis', m.uncertain.to_numpy())):
    k = k & ~drop; F.append((name, k.copy()))
O['criteria'] = [{'step': n, 'left': int(v.sum()), 'deaths': int(y[v].sum())} for n, v in F]
O['criteria_removed'] = {n: int(F[i][1].sum()-v.sum()) for i, (n, v) in enumerate(F[1:])}
json.dump(O, open(RES/'source_files.json', 'w'), indent=1); print(json.dumps(O))

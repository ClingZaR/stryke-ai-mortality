"""Table 1 and cohort flow (aggregates; counts under 10 hidden)."""
import json; from common import *
X,y,m=cohort('main'); A,ma=load(); O={'flow':{'rows':len(pd.read_csv(ROOT/'clean_data.csv')),'people_with_outcome':len(A),'non_stroke':int(ma.nonstroke.sum()),'no_type':int((~ma.nonstroke&~ma.typed).sum()),'main':len(y),'deaths':int(y.sum()),'all_deaths':int(ma.y.sum())}}
h=lambda a,b:f'{a}/{b}' if a>=10 else f'<10/{b}'
O['ageband']={'u50':h(int(y[X.age<50].sum()),int((X.age<50).sum())),'o50':h(int(y[X.age>=50].sum()),int((X.age>=50).sum())),'u50_rate':float(y[X.age<50].mean()),'o50_rate':float(y[X.age>=50].mean()),'o50_n':int((X.age>=50).sum())}
O['type']={k:{'n':int(g.sum()),'deaths':int(y[g].sum()),'rate':float(y[g].mean())} for k,g in {'isch':((X.ich==0)&(X.sah==0)).to_numpy(),'ich':(X.ich==1).to_numpy(),'sah':(X.sah==1).to_numpy()}.items()}
O['src']={'excel':int(m.inraw.sum()),'other':int((~m.inraw).sum()),'other_deaths':int(y[(~m.inraw).to_numpy()].sum()),'excel_deaths':int(y[m.inraw.to_numpy()].sum())}
for c in('age','sbp','dbp','glucose','inr'): O[c]={g:[float(q) for q in X[c][k].quantile([.5,.25,.75])] for g,k in(('all',y>=0),('alive',y==0),('dead',y==1))}|{'missing':float(X[c].isna().mean())}
for c in('male','htn','dm'): O[c]={g:[int(X[c][k].sum()),int(X[c][k].notna().sum())] for g,k in(('all',y>=0),('alive',y==0),('dead',y==1))}|{'missing':float(X[c].isna().mean())}
for c in('troponin','chol','weight'): O[c]={'missing':float(X[c].isna().mean())}
O['ecg']={'missing':float(X.ecg_miss.mean())}
json.dump(O,open(RES/'describe.json','w'),indent=1); print(json.dumps(O))

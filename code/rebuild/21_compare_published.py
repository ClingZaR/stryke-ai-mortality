"""Compare the counts published for the source cohort (PLoS One 2026, e0355300) with our file, with and without patients aged 50 or over. Prints totals only."""
from common import *
from common import _id
d=pd.read_csv(ROOT/'clean_data.csv',encoding='utf-8-sig'); d.columns=[c.strip() for c in d.columns]
print('file rows after duplicate',len(d),'typed',d[T].notna().sum())
t=d[T].astype(str).str.lower(); typ=d[T].notna(); age=pd.to_numeric(d.Age,errors='coerce'); g=d[typ]; a=age[typ]
yn=lambda q,c:q[c].astype(str).str.strip().str.lower()
P=[('Male','Gender','male',328,419),('Hypertension','Known case of Hypertension (YES/NO)','yes',175,385),('Diabetes','known case of diabetes (YES/NO)','yes',94,385),('Coronary','known case of coronary heart disease (YES/NO)','yes',27,378),('Prev stroke','Personal previous history of stoke (YES/NO)','yes',17,364),('AF','known case of atrial fibrillation (YES/NO)','yes',4,380),('No warfarin','Are they on warfarin, or heparin before admission (YES/NO)','no',384,389),('IV lysis','IV fibrinolytic therapy is given (YES/NO)','yes',37,393),('Aspirin','Aspirin administered (YES/NO)','yes',177,419),('LAA','Large-artery atherosclerosis (YES/NO)','yes',60,267),('SVD','Small-vessel disease (YES/NO)','yes',48,343),('Undetermined','Undetermined cause of stroke (YES/NO)','yes',196,419),('Transform','Intracranial bleeding within 24hrs (YES/NO)','yes',21,339),('Thrombophilia','Thrombophilia (YES/NO)','yes',3,158),('Cardioembolic','cardioembolic stroke (YES/NO)','yes',8,284),('Family hx','Family History of Stroke','yes',3,123),('Death',DO,'yes',53,418)]
print(f"{'item':14}{'published':>12}{'ours all':>12}{'ours <50':>12}")
for n,c,v,x,N in P:
    f=lambda q:(lambda s:f"{(s==v).sum()}/{(~s.isin(['nan',''])).sum()}")(yn(q,c)); print(f"{n:14}{f'{x}/{N}':>12}{f(g):>12}{f(g[a<50]):>12}")
print('ECG',g['ECG at admission'].astype(str).str.lower().value_counts().to_dict(),'| <50',g[a<50]['ECG at admission'].astype(str).str.lower().value_counts().to_dict(),'| published 141/45/63')
print('types all',g[T].str.lower().value_counts().to_dict(),'| <50',g[a<50][T].str.lower().value_counts().to_dict(),'| published 210/114/95')
print('age published 39.99 sd 7.24'); 
for n,q in (('all typed',a),('<50',a[a<50]),('<=50',a[a<=50]),('<52',a[a<52]),('<55',a[a<55]),('all rows <50',age[age<50])): print(f'{n:14} n={q.notna().sum()} mean {q.mean():.2f} sd {q.std():.2f}')
for k in ('isch','hemorrhagic stroke','subarach'):
    q=a[g[T].str.lower().str.contains(k)]; print(k,'n',len(q),'50+',(q>=50).sum(),'mean',round(q.mean(),2),'sd',round(q.std(),2))
b=g[g[T].str.lower().str.contains('isch')]; e=g[g[T].str.lower().str.contains('hemorrhagic')]; od=lambda q:(yn(q,DO)=='yes').sum()/(yn(q,DO)=='no').sum(); print('odds ratio death ICH v isch: all ages',round(od(e)/od(b),2),'| <50',round(od(e[a[e.index]<50])/od(b[a[b.index]<50]),2),'| published 3.41')
u,w=g[a<50],g; hb=lambda q:(q[T].str.lower().str.contains('isch')&(yn(q,DO)=='yes')).sum()

import json
w=lambda q:{'patients':len(q),'male':int((yn(q,'Gender')=='male').sum()),**{n:int((yn(q,c)==v).sum()) for n,c,v,_,_ in P if n in('Hypertension','Diabetes','Coronary','Undetermined','SVD','Death')},'ich':int((q[T].str.lower()=='hemorrhagic stroke').sum()),'sah':int(q[T].str.lower().str.contains('subarach').sum())}
al=pd.to_numeric(d.Age,errors='coerce'); fl=lambda q:[float(q.mean()),float(q.std())]
json.dump({'all':w(g),'under_50':w(g[a<50]),'over_50':int((a>=50).sum()),'age_all':fl(a),'age_under_50_any_label':fl(al[al<50]),'n_under_50_any_label':int((al<50).sum()),'or_all':float(od(e)/od(b)),'or_under_50':float(od(e[a[e.index]<50])/od(b[a[b.index]<50]))},open(RES/'published.json','w'),indent=1)

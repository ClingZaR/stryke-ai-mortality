"""International Stroke Trial: intention to treat and a test of individual effects."""
import json, warnings; warnings.filterwarnings('ignore')
from common import *
import statsmodels.api as sm
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.model_selection import KFold
from econml.grf import CausalForest
d=pd.read_csv(ROOT/'IST_data.csv',encoding='latin1',low_memory=False); d.columns=[c.strip() for c in d.columns]
A={'aspirin':(d.RXASP=='Y').to_numpy()*1.,'heparin':(d.RXHEP!='N').to_numpy()*1.}
occ=pd.to_numeric(d.OCCODE).to_numpy(); kn=np.isin(occ,[1,2,3,4])
Y={'death_14d':((pd.to_numeric(d.ID14)==1).to_numpy()*1.,np.ones(len(d),bool)),'death_6m':((occ==1)*1.,kn),'dead_or_dependent_6m':(np.isin(occ,[1,2])*1.,kn)}
age=pd.to_numeric(d.AGE).to_numpy(float)
X=pd.DataFrame({'age':age,'male':(d.SEX=='M')*1.,'delay':pd.to_numeric(d.RDELAY),'sbp':pd.to_numeric(d.RSBP),'drowsy':(d.RCONSC=='D')*1.,'uncon':(d.RCONSC=='U')*1.,'af':(d.RATRIAL=='Y')*1.,'af_miss':(~d.RATRIAL.isin(['Y','N']))*1.,'sleep':(d.RSLEEP=='Y')*1.,'ct':(d.RCT=='Y')*1.,'infarct':(d.RVISINF=='Y')*1.,'prior_hep':(d.RHEP24=='Y')*1.,'prior_asp':(d.RASP3=='Y')*1.})
for i in range(1,9): X[f'def{i}']=(d[f'RDEF{i}']=='Y')*1.
for t in('TACS','LACS','POCS','OTH'): X[t]=(d.STYPE==t)*1.
X=X.fillna(X.median()); O={'n':len(d),'under_55':int((age<55).sum()),'under_50':int((age<50).sum()),'average':{},'age_interaction':{},'individual':{}}
for a,w in A.items():
    for o,(v,k) in Y.items():
        for g,q in(('all',age>0),('under_55',age<55),('under_50',age<50)):
            t,c=v[k&q&(w==1)],v[k&q&(w==0)]; p1,p0=t.mean(),c.mean(); se=np.sqrt(p1*(1-p1)/len(t)+p0*(1-p0)/len(c)); rr=p1/p0; sr=np.sqrt((1-p1)/t.sum()+(1-p0)/c.sum())
            O['average'][f'{a}|{o}|{g}']={'treated':[int(t.sum()),len(t)],'control':[int(c.sum()),len(c)],'risk_treated':p1,'risk_control':p0,'rd':p1-p0,'rd_ci':[p1-p0-1.96*se,p1-p0+1.96*se],'rr':rr,'rr_ci':[rr*np.exp(-1.96*sr),rr*np.exp(1.96*sr)]}
        f=sm.OLS(v[k],sm.add_constant(np.c_[w,(age-70)/10,w*(age-70)/10][k])).fit(cov_type='HC1'); O['age_interaction'][f'{a}|{o}']={'rd_change_per_10y':float(f.params[3]),'ci':[float(z) for z in f.conf_int()[3]],'p':float(f.pvalues[3])}
def one(a,o,meth,seed):
    v,k=Y[o]; other=A['heparin' if a=='aspirin' else 'aspirin'][k]; Q=np.c_[X.to_numpy(float)[k],other]; y,w=v[k],A[a][k]; ag=age[k]; n=len(y); tau,m1,m0=np.zeros((3,n))
    mk=lambda:HGB(max_iter=150,learning_rate=.05,max_leaf_nodes=8,min_samples_leaf=100,l2_regularization=5,random_state=seed)
    for tr,te in KFold(5,shuffle=True,random_state=seed).split(Q):
        a1,a0=tr[w[tr]==1],tr[w[tr]==0]; m1[te]=mk().fit(Q[a1],y[a1]).predict_proba(Q[te])[:,1]; m0[te]=mk().fit(Q[a0],y[a0]).predict_proba(Q[te])[:,1]
        tau[te]=m1[te]-m0[te] if meth=='t_learner' else CausalForest(500,min_samples_leaf=50,max_samples=.3,honest=True,inference=False,random_state=seed,n_jobs=1).fit(Q[tr],w[tr],y[tr]).predict(Q[te]).ravel()
    ps=m1-m0+w*(y-m1)/.5-(1-w)*(y-m0)/.5
    r={}
    for g,q in(('all',ag>0),('under_55',ag<55)):
        t,s=tau[q],ps[q]; f=sm.OLS(s,sm.add_constant(t-t.mean())).fit(cov_type='HC1'); r[g]={'slope':[float(f.params[1]),*map(float,f.conf_int()[1])]}
        b=-t; rank=b.argsort().argsort(); qt=rank*4//len(b); r[g]['benefit_by_quarter']=[[float(-s[qt==j].mean()),float(1.96*s[qt==j].std()/np.sqrt((qt==j).sum())),float(b[qt==j].mean())] for j in range(4)]
        od=np.argsort(-b); u=-s[od]; u=u-u.mean(); nn=len(u); wt=np.array([np.sum(1/np.arange(i,nn+1)) for i in [1]])[0]-np.r_[0,np.cumsum(1/np.arange(1,nn))]
        au=float((u*wt).mean()); se=float((u*(wt-wt.mean())).std()/np.sqrt(nn)); r[g]['autoc']=[au,au-1.96*se,au+1.96*se]
    r['sd_pred']=float(tau.std()); return r
jobs=[(a,o,me,SEED+s) for a in A for o in('death_6m','dead_or_dependent_6m') for me in('t_learner','causal_forest') for s in range(5)]
R=Parallel(8)(delayed(one)(*j) for j in jobs)
for a in A:
    for o in('death_6m','dead_or_dependent_6m'):
        for me in('t_learner','causal_forest'):
            z=[r for j,r in zip(jobs,R) if j[:3]==(a,o,me)]
            O['individual'][f'{a}|{o}|{me}']={'sd_pred':float(np.median([q['sd_pred'] for q in z])),**{g:{'slope':np.median([q[g]['slope'] for q in z],0).tolist(),'autoc':np.median([q[g]['autoc'] for q in z],0).tolist(),'benefit_by_quarter':np.median([q[g]['benefit_by_quarter'] for q in z],0).tolist()} for g in('all','under_55')}}
json.dump(O,open(RES/'ist.json','w'),indent=1)
for k,v in O['average'].items(): print(k,v['treated'],v['control'],f"RD {100*v['rd']:.2f} ({100*v['rd_ci'][0]:.2f},{100*v['rd_ci'][1]:.2f}) RR {v['rr']:.3f} ({v['rr_ci'][0]:.3f},{v['rr_ci'][1]:.3f})")
for k,v in O['age_interaction'].items(): print('age x',k,np.round([100*v['rd_change_per_10y'],*[100*c for c in v['ci']]],2),'p',round(v['p'],3))
for k,v in O['individual'].items(): print(k,'sd',round(v['sd_pred'],4),'| all slope',np.round(v['all']['slope'],2),'autoc',np.round(v['all']['autoc'],4),'Q ben',np.round([100*q[0] for q in v['all']['benefit_by_quarter']],1),'| <55 slope',np.round(v['under_55']['slope'],2))

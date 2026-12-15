"""Figures for the paper, drawn only from aggregate results files."""
import json; from common import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT=ROOT/'Paper'/'source'; J=lambda f:json.load(open(RES/f'{f}.json'))
B,R,K,G='#2a78d6','#eb6834','#222222','#8a8a8a'
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':G,'axes.labelcolor':K,'xtick.color':K,'ytick.color':K,'axes.linewidth':.6,'pdf.fonttype':42})
def save(f,n): f.savefig(OUT/n,bbox_inches='tight',pad_inches=.02,metadata={'Author':'Omar Nabulsi','Creator':None,'Producer':None,'CreationDate':None}); plt.close(f)
S,TP,CU=J('noage_source'),{'models':J('review_checks')['later']},J('noage_curves')
N=[('type','Stroke type only'),('ridge_core','Ridge, core'),('firth_core','Firth, core'),('ridge_ext','Ridge, extended'),('rf_ext','Random forest'),('xgb_ext','XGBoost'),('catboost_ext','CatBoost'),('tabpfn_ext','TabPFN v2'),('tabicl_ext','TabICLv2')]
f,(a,b)=plt.subplots(2,1,figsize=(3.45,4.1),gridspec_kw={'height_ratios':[9,7],'hspace':.6}); Y=np.arange(len(N))[::-1]
e=[S['models'][k]['auc'] for k,_ in N]; a.hlines(Y+.14,[x['ci'][0] for x in e],[x['ci'][1] for x in e],color=B,lw=1.6); a.plot([x['est'] for x in e],Y+.14,'o',color=B,ms=5,mec='w',mew=.6,label='Cross-validation, all years')
TT=[(y0,TP['models'][k]['auc']) for y0,(k,_) in zip(Y,N) if k in TP['models']]; a.hlines([t[0]-.14 for t in TT],[t[1]['ci'][0] for t in TT],[t[1]['ci'][1] for t in TT],color=R,lw=1.6); a.plot([t[1]['est'] for t in TT],[t[0]-.14 for t in TT],'s',color=R,ms=4.6,mec='w',mew=.6,label='Trained to 2020, tested 2021 on')
a.axvline(.5,color=G,lw=.8,ls=(0,(3,2))); a.set_yticks(Y,[n for _,n in N]); a.set_xlim(.3,.9); a.set_ylim(-.6,len(N)-.4); a.set_xlabel('AUC (dashed line = chance)')
a.set_title('(a) AUC by model',fontsize=8,loc='left',pad=16,x=-.42); a.legend(loc='lower center',bbox_to_anchor=(.3,.97),ncol=1,frameon=False,handletextpad=.2,fontsize=7,labelspacing=.2)
M=[k for k,_ in N if k not in('type','ridge_core')]; Y2=np.arange(len(M))[::-1]
for o,w,c,mk,l in((.14,'simultaneous',B,'o','All comparisons together'),(-.14,'refit',R,'s','Allowing for refitting')):
    v=[S['gain'][k][w] for k in M]; b.hlines(Y2+o,[x['ci'][0] for x in v],[x['ci'][1] for x in v],color=c,lw=1.6); b.plot([x['est'] for x in v],Y2+o,mk,color=c,ms=4.6,mec='w',mew=.6,label=l)
b.axvline(0,color=G,lw=.8,ls=(0,(3,2))); b.set_yticks(Y2,[dict(N)[k] for k in M]); b.set_xlabel('Gain in AUC over ridge with the core set'); b.set_title('(b) Gain over the reference',fontsize=8,loc='left',pad=16,x=-.42); b.legend(loc='lower center',bbox_to_anchor=(.3,.96),ncol=1,frameon=False,handletextpad=.2,fontsize=7,labelspacing=.2)
for q in(a,b): q.tick_params(axis='y',length=0); q.spines['left'].set_visible(False)
save(f,'fig_auc.pdf')
f,(a,b,e)=plt.subplots(1,3,figsize=(7.1,1.8),gridspec_kw={'wspace':.4})
a.plot([0,.8],[0,.8],color=G,lw=.8,ls=(0,(3,2)))
for k,c,s,l in(('ridge_core',B,'-','No resampling'),('ridge_core_smote',R,'--','SMOTE')): v=CU['calibration_curve'][k]; a.plot(v['x'],v['y'],color=c,ls=s,lw=1.8,label=l)
a.set(xlim=(0,.8),ylim=(0,.8),xlabel='Predicted risk of death',ylabel='Observed risk (smoothed)'); a.text(.5,.62,'ideal',color=K,fontsize=7); a.legend(frameon=False,loc='upper left',fontsize=7)
x=[t*100 for t in CU['thresholds']]
for k,c,s,l in(('ridge_core',B,'-','Ridge, core'),('type',K,'-.','Stroke type only'),('ridge_core_smote',R,'--','Ridge with SMOTE')): b.plot(x,CU['net_benefit'][k]['est'],color=c,ls=s,lw=1.8,label=l)
v=CU['net_benefit']['ridge_core']; b.fill_between(x,v['low'],v['high'],color=B,alpha=.15,lw=0)
b.plot(x,CU['treat_all'],color=G,lw=1.2,ls=':',label='Flag everyone'); b.axhline(0,color=K,lw=.7); b.text(39.5,-.035,'flag no one',fontsize=6.5,ha='right',color=K); b.set(ylim=(-.16,.26),xlim=(5,40),xlabel='Risk threshold (%)',ylabel='Net benefit'); b.legend(frameon=False,loc='upper right',fontsize=6.5,labelspacing=.25)
cv=J('ist_mortality_B')['curve']
for k,c,mk,ls,l in(('ridge_sev',B,'s','-','Ridge, with severity'),('rf_sev',R,'o','-','Random forest, with severity'),('ridge_nosev',K,'D','-.','Ridge, no severity')):
    v=cv[k]; x=[q['deaths'] for q in v]; e.fill_between(x,[q['low'] for q in v],[q['high'] for q in v],color=c,alpha=.12,lw=0); e.plot(x,[q['auc'] for q in v],ls=ls,marker=mk,color=c,lw=1.6,ms=4.2,mec='w',mew=.5,label=l)
e.set_xscale('log'); e.minorticks_off(); e.set_xticks(x,[str(q) for q in x]); e.set(xlabel='Deaths used for training',ylabel='AUC in other countries',ylim=(.55,.95)); e.legend(frameon=False,loc='upper left',fontsize=6.5,labelspacing=.25,borderaxespad=.1)
for q,t in((a,'(a) Calibration, ridge, core'),(b,'(b) Decision curves'),(e,'(c) Trial: deaths and severity')): q.set_title(t,fontsize=8,loc='left')
save(f,'fig_calibration.pdf')
ic=J('ist_checks')['individual']; f,A=plt.subplots(1,2,figsize=(3.45,1.75),sharey=True,gridspec_kw={'wspace':.1})
for a,dr in zip(A,('aspirin','heparin')):
    for me,c,mk,o,l in(('t_learner',B,'o',-.18,'T-learner'),('causal_forest',R,'s',0,'Causal forest'),('interaction_logit',K,'D',.18,'Regression')):
        for j,(oc,_) in enumerate((('death_6m','Death'),('dead_or_dependent_6m','Dead or dependent'))):
            e=ic[f'{dr}|{oc}']['all'][me]['slope']; a.vlines(j+o,e[1],e[2],color=c,lw=1.6); a.plot(j+o,e[0],mk,color=c,ms=4.5,mec='w',mew=.5,label=l if j==0 else None)
    a.axhline(0,color=G,lw=.8); a.axhline(1,color=G,lw=.8,ls=(0,(3,2))); a.set_title(dr.capitalize(),fontsize=8); a.set_xticks([0,1],['Death','Dead or\ndependent']); a.set_xlim(-.5,1.5)
A[0].set_ylabel('Calibration slope'); A[0].text(-.45,1.04,'ideal',fontsize=7,color=K); A[0].set_ylim(-1.45,1.25); h,l=A[0].get_legend_handles_labels(); f.legend(h,l,ncol=3,frameon=False,loc='lower center',bbox_to_anchor=(.5,.96),handletextpad=.2,columnspacing=1); save(f,'fig_ist.pdf')


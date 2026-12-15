"""TabPFN v2 run locally on the GPU. Telemetry off; no data leaves the PC."""
import os, sys; os.environ['TABPFN_DISABLE_TELEMETRY']='1'; os.environ['HF_HUB_DISABLE_TELEMETRY']='1'; os.environ['DO_NOT_TRACK']='1'
import importlib, time; from common import *
from tabpfn import TabPFNClassifier; from tabpfn.constants import ModelVersion
from sklearn.datasets import make_classification; from sklearn.model_selection import StratifiedKFold
N=importlib.import_module('01_nested_cv'); mk=lambda s:TabPFNClassifier.create_default_for_version(ModelVersion.V2,device='cuda',random_state=s)
if sys.argv[1]=='test':
    X,y=make_classification(200,8,random_state=0); t=time.time(); print(mk(0).fit(X,y).predict_proba(X[:3]).shape,f'{time.time()-t:.1f}s'); sys.exit()
# hospital data: refuse every network connection from this process
import socket
def _blocked(*a,**k): raise OSError('network blocked while hospital data is loaded')
socket.socket.connect=_blocked; socket.socket.connect_ex=_blocked; socket.create_connection=_blocked
for c in sys.argv[1:]:
    X,y,_=cohort(c); X=X[EXT].to_numpy(float); P=np.full((10,len(y)),np.nan); H=P.copy()
    for r,k,a,b in N.splits(y,10):
        s=SEED+100*r+k; oof=np.zeros(len(a))
        for i,j in StratifiedKFold(5,shuffle=True,random_state=s).split(a,y[a]): oof[j]=mk(s).fit(X[a[i]],y[a[i]]).predict_proba(X[a[j]])[:,1]
        P[r,b]=mk(s).fit(X[a],y[a]).predict_proba(X[b])[:,1]; H[r,b]=N.threshold(y[a],oof)
    np.savez(PRIV/f'oof_tabpfn_{c}.npz',p=P,h=H); print(c,'done')

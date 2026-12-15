"""Shared loading, preprocessing and metrics. Prints and saves aggregates only."""
import os, re, csv
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
RES, PRIV = ROOT/'Results', ROOT/'Results'/'private'
SEED = 20261213
T = 'Type of stroke (possibly system variable)'; DO = 'Death outcome (YES/NO)'
CORE = ['age','male','sbp','dbp','glucose','inr','ich','sah','htn','dm']
EXT = CORE + ['troponin','chol','weight','prev_stroke','chd','anticoag','ecg_lvh','ecg_other','troponin_miss','chol_miss','ecg_miss']

CORE_NA = [c for c in ['age','male','sbp','dbp','glucose','inr','ich','sah','htn','dm'] if c != 'age']
def _s(x): return '' if x is None or (isinstance(x, float) and np.isnan(x)) else str(x).strip()
def _id(x): return re.sub(r'\.0$', '', _s(x))

def load():
    import openpyxl
    d = pd.read_csv(ROOT/'clean_data.csv', encoding='utf-8-sig'); d.columns = [c.strip() for c in d.columns]
    d['_id'] = d['CMRN'].map(_id)
    d = d.drop_duplicates('_id', keep='first')
    non, inraw, unc = set(), set(), set()
    for f in ('data_1.xlsx','data_2.xlsx','data_3.xlsx'):
        rs = list(openpyxl.load_workbook(ROOT/f, read_only=True, data_only=True).worksheets[0].iter_rows(values_only=True))
        h = [' '.join(_s(c).split()) for c in rs[0]]
        for r in rs[1:]:
            x = dict(zip(h, r)); i = _id(x.get('CMRN')); t = _s(x.get(T)).lower()
            if not i: continue
            inraw.add(i)
            if t.startswith('?'): unc.add(i)                         # diagnosis marked as uncertain
            if 'no evidence' in t or 'no stroke' in t or 'not stroke' in t or 'trauma' in t or 'transient' in t or 'tia' in t.split(): non.add(i)
    yn = lambda c: d[c].astype(str).str.strip().str.lower().map({'yes':1.,'no':0.})
    n = lambda c: pd.to_numeric(d[c], errors='coerce')
    ty, ecg = d[T].astype(str).str.lower(), d['ECG at admission'].astype(str).str.lower()
    X = pd.DataFrame({'age':n('Age'),'male':(d['Gender'].str.strip().str.lower()=='male')*1.,'sbp':n('BP_sys'),'dbp':n('BP_dia'),
      'glucose':n('Blood glucose at admission'),'inr':n('INR'),'ich':(ty=='hemorrhagic stroke')*1.,'sah':ty.str.contains('subarach')*1.,
      'htn':yn('Known case of Hypertension (YES/NO)'),'dm':yn('known case of diabetes (YES/NO)'),'troponin':n('Troponin level at admission'),
      'chol':n('Cholesterol level at admission'),'weight':n('Weight on admission'),'prev_stroke':yn('Personal previous history of stoke (YES/NO)'),
      'chd':yn('known case of coronary heart disease (YES/NO)'),'anticoag':yn('Are they on warfarin, or heparin before admission (YES/NO)'),
      'ecg_lvh':(ecg=='lvh')*1.,'ecg_other':(ecg=='other abnormalities')*1.})
    X['af'] = yn('known case of atrial fibrillation (YES/NO)'); X['prev_tia'] = yn('Personal previous history of Transient Ischemic Attack (YES/NO)')
    X['bmi'] = n('BMI'); X['bmi_miss'] = X.bmi.isna()*1.; X['pp'] = X.sbp-X.dbp
    yr = lambda c: pd.to_numeric(d[c].astype(str).str.extract(r'(20[12]\d)')[0], errors='coerce')
    year = yr('Hospital admission timing').fillna(yr('Timing of CT scan'))
    X['troponin_miss'] = X.troponin.isna()*1.; X['chol_miss'] = X.chol.isna()*1.; X['ecg_miss'] = d['ECG at admission'].isna()*1.
    X['troponin'] = np.log1p(X.troponin.clip(lower=0))
    m = pd.DataFrame({'y':yn(DO),'typed':d[T].notna(),'nonstroke':d['_id'].isin(non),'inraw':d['_id'].isin(inraw),'nat':d['Nationality'].astype(str).str.strip().str.lower(),
      'year':year,'mostly_missing':d.drop(columns=[c for c in ('Unnamed: 0','_id') if c in d.columns]).isna().mean(axis=1)>.5,'uncertain':d['_id'].isin(unc)})
    k = m.y.notna(); return X[k].reset_index(drop=True), m[k].reset_index(drop=True)

def cohort(name='main'):
    X, m = load()
    k = np.ones(len(m), bool) if name == 'all' else (m.typed & ~m.nonstroke).to_numpy().copy()
    if name in ('u50','traced_u50','source_u50'): k &= (X.age < 50).to_numpy()
    if name == 'source': k = m.typed.to_numpy().copy()                       # the source cohort as published
    if name == 'source_u50': k &= ~(m.mostly_missing | m.uncertain).to_numpy()   # remaining criteria of the source paper
    if name.startswith('traced'): k &= m.inraw.to_numpy()   # patients whose original stroke label could be checked
    return X[k].reset_index(drop=True), m.y[k].astype(int).to_numpy(), m[k].reset_index(drop=True)

def auc(y, p, w=None):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p, sample_weight=w)

def cal(y, p):
    """Calibration intercept (slope fixed at 1) and slope, by Newton logistic regression."""
    z = np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)))
    if np.std(z) < 1e-6: return np.nan, np.nan
    a = 0.
    for _ in range(30):
        q = 1/(1+np.exp(-(a+z))); a += (y-q).sum()/max((q*(1-q)).sum(),1e-9)
    b = np.array([0.,1.]); A = np.c_[np.ones_like(z), z]
    for _ in range(30):
        q = 1/(1+np.exp(-np.clip(A@b,-30,30))); H = (A*(q*(1-q))[:,None]).T@A + 1e-9*np.eye(2); b = b + np.linalg.solve(H, A.T@(y-q))
    return a, b[1]

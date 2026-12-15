import csv,collections,openpyxl,re
s=lambda x:'' if x is None else str(x).strip()
idn=lambda x:re.sub(r'\.0$','',s(x))
hide=lambda d:{k:(v if v>=10 else '<10') for k,v in d.items()}
r=list(csv.reader(open('clean_data.csv',encoding='utf-8-sig'))); h=r[0]; clean={idn(x[1]):dict(zip(h,x)) for x in r[1:]}
DO='Death outcome (YES/NO)'; raw={}
for f in ['data_1.xlsx','data_2.xlsx','data_3.xlsx']:
    ws=openpyxl.load_workbook(f,read_only=True,data_only=True).worksheets[0]
    rs=list(ws.iter_rows(values_only=True)); hh=[' '.join(s(c).split()) for c in rs[0]]
    rows=[dict(zip(hh,x)) for x in rs[1:] if sum(s(c)!='' for c in x)>3]
    ids=[idn(x.get('CMRN')) for x in rows]
    D=collections.Counter(s(x.get(DO)).lower() for x in rows)
    a=[float(m.group()) for x in rows if (m:=re.search(r'\d+(\.\d+)?',s(x.get('Age'))))]
    print(f,'| has death col',DO in hh,'| filled rows',len(rows),'unique IDs',len(set(ids)-{''}),'blank ids',ids.count(''),'in clean',len(set(ids)&set(clean)),'\n   death cats',len(D),hide({k:v for k,v in D.items() if k in('yes','no','')}),'| ages n',len(a),'<50',sum(z<50 for z in a),'50-64',sum(50<=z<65 for z in a),'65+',sum(z>=65 for z in a))
    ty=collections.Counter(s(x.get('Type of stroke (possibly system variable)')).lower()[:28] for x in rows); print('   types',len(ty),{k:v for k,v in ty.most_common(6) if v>=10})
    raw[f]=dict(zip(ids,rows))
ks=list(raw)
for i in range(3):
    for j in range(i): print('overlap',ks[j],ks[i],len(set(raw[ks[i]])&set(raw[ks[j]])-{''}))
allr=set().union(*[set(raw[k]) for k in ks])-{''}
print('union',len(allr),'| clean IDs found in raw',len(allr&set(clean)),'of',len(clean))
print('clean by source file',collections.Counter(tuple(k[5] for k in ks if i in raw[k]) for i in clean))
for k in ks:
    c=[clean[i] for i in raw[k] if i in clean]; print(k,'in clean',len(c),'deaths',sum(x[DO].lower()=='yes' for x in c))
    ex=[v for i,v in raw[k].items() if i and i not in clean]; print('   not in clean',len(ex), hide(collections.Counter(s(x.get(DO)).lower() for x in ex if s(x.get(DO)).lower() in('yes','no',''))))
dis=sum(1 for i in clean for k in ks if i in raw[k] and s(raw[k][i].get(DO)).lower() in('yes','no') and s(raw[k][i].get(DO)).lower()!=clean[i][DO].lower()); print('outcome disagreements raw v clean',dis)
def num(x):
    m=re.search(r'\d+(\.\d+)?',s(x)); return float(m.group()) if m else None
print('age disagreements',sum(1 for i in clean for k in ks if i in raw[k] and num(raw[k][i].get('Age')) is not None and abs(num(raw[k][i].get('Age'))-float(clean[i]['Age']))>1))
print('years in clean',hide(collections.Counter((re.findall(r'20\d\d',x['Hospital admission timing']) or ['none'])[0] for x in clean.values())))
print('=======')
hv=lambda c,m=10:{k:(v if v>=m else '<10') for k,v in c.most_common()}
allids=[x[1].strip() for x in r[1:]]; norm=collections.Counter(idn(i) for i in allids)
print('ids sharing normalised form',sum(v>1 for v in norm.values()),'| raw strings ending .0:',sum(i.endswith('.0') for i in allids))
rowsc=[dict(zip(h,x)) for x in r[1:]]
no=[x for x in rowsc if x[DO].strip()=='']; print('blank outcome rows',len(no))
key=lambda x:tuple(x[c] for c in h if c not in('','CMRN')); print('exact duplicate records ignoring ID',sum(v-1 for v in collections.Counter(map(key,rowsc)).values() if v>1))
T='Type of stroke (possibly system variable)'
def cat(t):
    t=t.lower()
    if not t: return 'blank'
    if 'no evidence' in t or 'no stroke' in t or 'not stroke' in t: return 'no evidence of stroke'
    if 'trauma' in t: return 'trauma-related bleed'
    if 'tia' in t.split() or 'transient' in t: return 'TIA'
    if 'subarach' in t or 'sah' in t: return 'SAH'
    i='isch' in t or 'infarct' in t; b=bool(re.search(r'ha?em+or|bleed|hematoma|\bich\b',t))
    if i and b: return 'both words'
    if b: return 'hemorrhagic'
    if i: return 'ischemic'
    return 'other text'
tab=collections.Counter(); dth=collections.Counter()
for i,x in clean.items():
    cs={cat(s(raw[k][i].get(T))) for k in ks if i in raw[k]}-{'blank'}
    c='+'.join(sorted(cs)) if cs else ('not in raw' if not any(i in raw[k] for k in ks) else 'blank in raw')
    tab[(c,x[T] or 'MISSING')]+=1; dth[c]+=x[DO].lower()=='yes'
print('raw type -> clean type'); [print('  ',k,v if v>=10 else '<10') for k,v in sorted(tab.items())]
print('deaths by raw type',hv(dth))
nr=[x for i,x in clean.items() if not any(i in raw[k] for k in ks)]
for n,g in (('NOT in raw',nr),('in raw',[x for i,x in clean.items() if any(i in raw[k] for k in ks)])):
    a=[float(x['Age']) for x in g]; print(n,len(g),'deaths',sum(x[DO].lower()=='yes' for x in g),'age 50+',sum(z>=50 for z in a),'under 18',(lambda q:q if q>=10 or q==0 else '<10')(sum(z<18 for z in a)),'| years',hv(collections.Counter((re.findall(r'20\d\d',x['Hospital admission timing']) or ['none'])[0] for x in g)))
print('age 50-54',sum(50<=float(x['Age'])<55 for x in rowsc),'deaths<50',sum(x[DO].lower()=='yes' and float(x['Age'])<50 for x in rowsc),'deaths<55',sum(x[DO].lower()=='yes' and float(x['Age'])<55 for x in rowsc))

print('duplicate person: rows identical apart from ID/row no.?')
g=collections.defaultdict(list)
for x in rowsc: g[idn(x['CMRN'])].append(x)
for v in g.values():
    if len(v)>1: print('  fields differing',sum(v[0][c]!=v[1][c] for c in h if c not in('','CMRN')),'of 41; same outcome',v[0][DO]==v[1][DO])
gp=collections.Counter(); gd=collections.Counter()
for i,x in clean.items():
    inr=any(i in raw[k] for k in ks); cs={cat(s(raw[k][i].get(T))) for k in ks if i in raw[k]}-{'blank'}
    e='non-stroke' if cs&{'no evidence of stroke','trauma-related bleed','TIA'} else ('type unknown' if not x[T] else 'stroke')
    if x[DO].strip()=='': e='no outcome'
    gp[e]+=1; gd[e]+=x[DO].lower()=='yes'
    if float(x['Age'])<50: gp[e+' <50']+=1; gd[e+' <50']+=x[DO].lower()=='yes'
print('eligibility',hv(gp),'deaths',hv(gd,5))

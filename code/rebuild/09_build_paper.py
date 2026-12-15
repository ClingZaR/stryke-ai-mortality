"""Fill the paper templates from Results/*.json, check every number, build the PDFs.
Usage: 09_build_paper.py path/to/tectonic
Token: <<file/path/to/value;format>>. Any numeral typed by hand must be listed in typed_numbers.txt with its source."""
import json, re, sys, subprocess
from common import ROOT, RES
S = ROOT/'Paper'/'source'; C = {}

def get(p):
    q = p.split('/'); d = C.setdefault(q[0], json.load(open(RES/f'{q[0]}.json')))
    for k in q[1:]: d = d[int(k)] if isinstance(d, list) else d[k]
    return d
def n(x, d):
    s = f'{x:.{d}f}'; s = s[1:] if float(s) == 0 and s[0] == '-' else s
    return s.replace('-', '$-$')
def rng(e, c, d): return f'{n(e,d)} ({n(c[0],d)} to {n(c[1],d)})'
F = {'f0': lambda v: n(v,0), 'f1': lambda v: n(v,1), 'f2': lambda v: n(v,2), 'f3': lambda v: n(v,3), 'f4': lambda v: n(v,4), 'g': lambda v: f'{v:g}', 'm3': lambda v: f'{v:.3f}', 'r0': lambda v: f'{v[0]} to {v[1]}',
     'a1': lambda v: n(abs(100*v),1), 'b1': lambda v: f'{n(-100*v[1],1)} to {n(-100*v[0],1)}',
     'r1': lambda v: f'{n(v[0],1)} to {n(v[1],1)}', 'cib': lambda v: f"{n(v['est'],2)}, {n(v['ci'][0],2)} to {n(v['ci'][1],2)}", 'lp1': lambda v: rng(100*v[0],[100*x for x in v[1:]],1),
     'cic': lambda v: f"{n(v['est'],2)}, 95\\% interval {n(v['ci'][0],2)} to {n(v['ci'][1],2)}",
    
     'p0': lambda v: n(100*v,0), 'p1': lambda v: n(100*v,1), 'int': lambda v: f'{v:,}',
     'ci4': lambda v: rng(v['est'],v['ci'],4), 'h2': lambda v: rng(100*v['est'],[100*x for x in v['ci']],2),
     'ci2': lambda v: rng(v['est'],v['ci'],2), 'ci3': lambda v: rng(v['est'],v['ci'],3), 'ciauc': lambda v: rng(v['auc'],v['ci'],2),
     'rd': lambda v: rng(100*v['rd'],[100*x for x in v['rd_ci']],1), 'rr': lambda v: rng(v['rr'],v['rr_ci'],2),
     'l2': lambda v: rng(v[0],v[1:],2), 'l3': lambda v: rng(v[0],v[1:],3),
     'iqr0': lambda v: rng(v[0],v[1:],0), 'iqr1': lambda v: rng(v[0],v[1:],1), 'iqr2': lambda v: rng(v[0],v[1:],2),
     'np': lambda v: f'{v[0]}/{v[1]} ({100*v[0]/v[1]:.0f}\\%)', 'of': lambda v: f'{v[0]:,}/{v[1]:,}', 'r2': lambda v: f'{n(v[0],2)} to {n(v[1],2)}',
     'r3': lambda v: f'{n(v[0],3)} to {n(v[1],3)}',
     'rp1': lambda v: rng(100*v['rd_change_per_10y'],[100*x for x in v['ci']],1)}

def fill(t):
    used = []
    def f(m):
        p, k = m.group(1).split(';'); v = F[k](get(p)); used.append((p,k,v)); return v
    return re.sub(r'<<([^<>]+)>>', f, t), used

def strip(t):
    t = re.sub(r'(?s)%NOTRACE.*?%TRACE', '', t)  # fixed settings copied from the code, and checklist item numbers
    t = re.sub(r'(?<!\\)%.*', '', t).split(r'\begin{document}')[-1].split(r'\begin{thebibliography}')[0]
    for r in (r'<<[^<>]+>>', r'\\(cite|ref|label|includegraphics|begin|end|setlength|parbox|multicolumn|setlength|item)(\[[^\]]*\])?(\{[^{}]*\})+', r'\\\\\[\d+pt\]', r'\{@\{\}[^}]*\}'):
        t = re.sub(r, ' ', t)
    return t

def check(name):
    t = (S/name).read_text(encoding='utf8')
    ok = {l.split('|')[0].strip() for l in (S/'typed_numbers.txt').read_text(encoding='utf8').splitlines() if '|' in l}
    bad = []
    for ln in strip(t).splitlines():
        l = ln
        for o in sorted(ok, key=len, reverse=True): l = l.replace(o, ' ')
        bad += [(x, ln.strip()[:110]) for x in re.findall(r'\d[\d.,]*', l)]
    body = t.split(r'\begin{thebibliography}')[0]
    return bad, [l[:90] for l in body.splitlines() if '--' in l or '\u2013' in l or '\u2014' in l]

if __name__ == '__main__':
    fail = 0
    for src, out in (('paper.template.tex','paper.tex'), ('supplement.template.tex','supplement.tex')):
        if not (S/src).exists(): continue
        t, used = fill((S/src).read_text(encoding='utf8')); (S/out).write_text(t, encoding='utf8')
        bad, dash = check(src); fail += len(bad)+len(dash)
        (S/out.replace('.tex','_number_trace.csv')).write_text('results file and path,format,value in paper\n'+'\n'.join(f'"{a}",{b},"{c}"' for a,b,c in used), encoding='utf8')
        print(src, len(used), 'numbers filled from results;', len(bad), 'untraced;', len(dash), 'dashes')
        for b in bad: print('  UNTRACED', b)
        for d in dash: print('  DASH', d)
        r = subprocess.run([sys.argv[1], out], cwd=S, capture_output=True, text=True, encoding='utf8', errors='replace')
        print('\n'.join(l for l in r.stderr.splitlines() if 'error' in l.lower() or 'Overfull' in l or 'undefined' in l.lower())[:2500], 'exit', r.returncode); fail += r.returncode
    sys.exit(bool(fail))

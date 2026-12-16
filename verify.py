"""Check the archived observations and reproduce the numerical bounds without a simulation."""
import sys
if not __debug__:
    raise SystemExit('Run without -O or PYTHONOPTIMIZE')
import csv, json, math, hashlib, argparse
from pathlib import Path
from collections import defaultdict
from decimal import Decimal
import outer, x8, e2

def records(tag):
    return json.loads(Path('data',tag+'.json').read_text())

def lines(tag):
    return list(map(json.loads,Path('data',tag+'.jsonl').read_text().splitlines()))

def rank4(columns):
    # Polynomial basis 1, u with u^2 = u + 1. Eliminate columns independently of the lattice code.
    def mul(i,j):
        v = (i if j & 1 else 0) ^ (i << 1 if j & 2 else 0)
        return v ^ (7 if v & 4 else 0)
    basis = {}
    for col in columns:
        w = list(col)
        for j, v in enumerate(w):
            if not v:
                continue
            if j not in basis:
                basis[j] = [mul(mul(v,v),a) for a in w]
                break
            w[:] = [a ^ mul(v,b) for a,b in zip(w,basis[j])]
    return len(basis)

def check_fields():
    rows = records('x2b')
    assert len(rows)==360
    points = outer.lattice(4,3)[0]
    designs = {(c['D']+3,c['q4']) for c in rows if c['r']==3 and c['q4'] is not None}
    assert designs
    for n,a in designs:
        m = outer.design(4,3,n,a)
        assert sum(m)==n and rank4([p for p,t in zip(points,m) if t])==3
    print('GF(4) designs of rank 3:',len(designs))
    v = records('x19')
    assert len(v['designs'])==5 and len(v['expected_remainder'])==3 and len(v['hetero'])==10
    assert sorted(c['t'] for c in v['hetero'])==list(range(10))
    for c in v['designs']:
        assert c['r']==c['rank'] and sum(c['multiplicities'])==c['n']
        assert [x[0] for x in c['failing_sets']]==list(range(c['a2']+1,c['a2']+1+c['r']))
    assert all(abs(c['exact']-c['recorded'])<1e-12 for c in v['expected_remainder'])
    assert records('x21')==dict(codes=200,loss_sets=10656,identity_holds=True)
    grid=list(csv.DictReader(open('data/x2a.csv')))
    assert len(grid)==1368
    for q,counts in ((2,[102,7,0]),(4,[55,1,0]),(8,[27,0,0])):
        assert [sum(int(r['q'+str(q)])>int(r['q256']) for r in grid if float(r['e'])==e) for e in (.01,.05,.1)]==counts
    assert e2.select(19,0,2,.01,.1,1)==1

def main(fresh):
    if not fresh:
        for line in Path('SHA256SUMS').read_text().splitlines():
            checksum,file=line.split(maxsplit=1)
            assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==checksum,file
    print('Table I. Reserve, worst case, last lower >= 0.99, first upper <= 0.02')
    for a in range(5):
        c = records('x8')['budgets'][str(a)]
        P=x8.pieces(120,24,a,2)
        lo,hi=c['last_lower_ge_099'],c['first_upper_le_002']
        assert x8.bound(P,lo)[1]>=Decimal('.99')>x8.bound(P,lo+1)[1]
        assert x8.bound(P,hi-1)[0]>Decimal('.02')>=x8.bound(P,hi)[0]
        print(a,2**(a+1),lo,hi)
    x=lines('x1')
    assert len(x)==len({(c['ens'],c['M'],c['t']) for c in x})==950
    print('Table II. Ensemble, receivers, successes for budgets 0 through 4')
    for ens,m in sorted({(r['ens'],r['M']) for r in x}):
        y=[r for r in x if (r['ens'],r['M'])==(ens,m)]
        assert len(y)==50
        print(ens,m,*[sum(r['REP'][a]==r['D']-a for r in y) for a in range(5)])
    z=records('x18')
    assert len(z)==len({(r['ens'],r['M'],r['t']) for r in z})==600
    groups=[[r['REP'][0]==r['D'] for r in x if 100*r['M']<=91*(r['k']-r['D']+1)],
            [r['rows']==r['Dmax'] for r in records('x5') if 100*r['M']<=91*(121-r['Dmax'])],
            [r['rep'] for r in z if r['M']==88],
            [r['rows']==24 for r in records('x9') if r['M']==64]]
    assert [(len(y),sum(y)) for y in groups]==[(450,450),(300,299),(100,100),(50,50)]
    print('Descriptive subset:',sum(map(sum,groups)),'/',sum(map(len,groups)))
    print('Table III. M, full hitting, one pass, independent, restarts, sequence')
    for m in [88,96,97,98,104,112]:
        y=[r for r in z if r['ens']=='LT' and r['M']==m]
        assert len(y)==50
        mi=[r['mi'] for r in records('x11') if r['M']==m]
        assert len(mi)==(0 if m==112 else 50)
        fh,rep,rs,bt=[sum(r[k] for r in y) for k in ('fh','rep','rs','bt')]
        print(m,fh,rep,sum(mi) if mi else '-',rs,bt)
    print('Table IV. Length, binary traffic, MDS traffic, price ratio')
    for c in records('x2c'):
        d=c['priv_bin']-c['priv_lim']
        assert math.isclose(d*8007/(840*c['r']),c['breakeven'],abs_tol=1e-12)
        print(c['n'],*(round(c[k],2) for k in ('priv_bin','priv_lim','breakeven')))
    runs=defaultdict(list)
    for r in lines('x3'):
        runs[r['M'],r['e'],r['r'],r['lam'],r['burst']].append(r)
    residual=[]
    for key,y in runs.items():
        if key[-1]: continue
        n=sum(r['trials'] for r in y)
        p=y[0]['exact']
        assert len(y)==10 and n==200000
        residual.append(abs(sum(r['fails'] for r in y)-n*p)/math.sqrt(n*p*(1-p)))
    assert len(residual)==12 and max(residual)<1.52
    print('Largest error in standard errors:',round(max(residual),2))
    check_fields()
    if not fresh:
        def totals(tag):
            timing=records(tag)
            assert timing['T']==10 and len(timing['rows'])==300
            return [sum(row[m] is not None and row[m]<=10 for row in timing['rows']
                        if (row['ens'],row['M'])==(ens,M))
                    for ens in ('LT','UN') for M in (98,104,112) for m in ('rs','bt')]
        a,b=totals('x20'),totals('x20_ilk')
        assert a==[36,50,39,45,0,0,39,50,42,47,0,0]
        assert max(abs(u-v) for u,v in zip(a,b))==3
    print('Checks passed.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fresh',action='store_true',help='Check an independently regenerated data directory without the original file digests.')
    main(parser.parse_args().fresh)

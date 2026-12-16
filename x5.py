"""X5: REP with a = 0 for other deficit ratios and for unequal deficits."""
import json, random
from multiprocessing import Pool
import x1
from rep import design
K = 120
def instance(kind, D, M, t):
    j = 0
    while True:
        g = x1.rng('R27', 'X5', kind, D, M, t, j); degs, pr = x1.degree_law('gi', K); pool = []
        for _ in range(2 * K):
            d = int(g.choice(degs, p=pr)); v = 0
            for s in g.choice(K, size=d, replace=False): v |= 1 << int(s)
            pool.append(v)
        nulls = []; ok = True
        for _ in range(M):
            basis = {}; order = g.permutation(2 * K)
            if kind == 'eq':
                for x in order:
                    x1.insert(basis, pool[int(x)])
                    if len(basis) == K - D: break
                if len(basis) != K - D: ok = False; break
            else:
                for x in order[:96]: x1.insert(basis, pool[int(x)])
            nulls.append(x1.nullspace(basis, K))
        if ok: return nulls
        j += 1
def job(arg):
    kind, D, M, t = arg
    nulls = instance(kind, D, M, t); Dm = max(len(n) for n in nulls)
    rows, missed = design(nulls, K, 0, random.Random(t))
    return dict(kind=kind, D=D, M=M, t=t, Dmax=Dm, dmin=min(len(n) for n in nulls), rows=None if rows is None else len(rows))
if __name__ == '__main__':
    cells = [('eq', 12, M) for M in (16, 64, 120)] + [('eq', 48, M) for M in (16, 64, 120)] + [('eq', 24, 120)] + [('nat', 0, M) for M in (16, 64, 120)]
    with Pool(9) as pl: res = pl.map(job, [c + (t,) for c in cells for t in range(50)], chunksize=2)
    json.dump(res, open('data/x5.json', 'w'))
    for c in cells:
        S = [r for r in res if (r['kind'], r['D'], r['M']) == c]
        print(c, 'zero excess', sum(r['rows'] == r['Dmax'] for r in S), 'of', len(S), 'deficits', min(r['dmin'] for r in S), max(r['Dmax'] for r in S))

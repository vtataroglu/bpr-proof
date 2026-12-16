"""X12: REP with the linear solve stage also for more than k active receivers (rep.design tries it only for
at most k), on the cells of X1 with k = 120 and M in {128, 256, 512}; same instances and seeds. data/x12.json."""
import json, random
from multiprocessing import Pool
import x1
from rep import design
def job(arg):
    ens, M, t = arg; nulls, k, D, j = x1.instance(ens, M, t); out = []
    for a in x1.BUD:
        rows, _ = design(nulls, 10 ** 9, a, random.Random(1000 * t + a)); out.append(None if rows is None else len(rows))
    return dict(ens=ens, M=M, t=t, D=D, REPU=out)
if __name__ == '__main__':
    args = [(e, M, t) for e in ('L1', 'L3') for M in (128, 256, 512) for t in range(50)]; args.sort(key=lambda a: -a[1])
    with Pool(9) as pl: R = pl.map(job, args, chunksize=1)
    json.dump(R, open('data/x12.json', 'w'))
    old = {(r['ens'], r['M'], r['t']): r['REP'] for r in map(json.loads, open('data/x1.jsonl'))}
    z = lambda rows, D: [rows[a] is not None and rows[a] == D - a for a in x1.BUD]
    for e in ('L1', 'L3'):
        for M in (128, 256, 512):
            S = [r for r in R if (r['ens'], r['M']) == (e, M)]
            print(e, M, 'unrestricted', [sum(z(r['REPU'], r['D'])[a] for r in S) for a in x1.BUD], 'restricted', [sum(z(old[(e, M, r['t'])], r['D'])[a] for r in S) for a in x1.BUD])

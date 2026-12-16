"""REP on the 1200 development instances (seed prefix R26), budget 0, with an independent rank check."""
import json, random
from multiprocessing import Pool
from e1 import instance, MS, POPS, TRIALS, insert
from rep import design
def job(a):
    pop, M, t = a
    pool, picks, nulls, j = instance(pop, M, t)
    rows, missed = design(nulls, 120, 0, random.Random(t)); D = max(len(n) for n in nulls); ok = rows is not None
    if ok:
        for used in picks:
            b = {}
            for x in used: insert(b, pool[x])
            for w in rows: insert(b, w)
            ok &= len(b) == 120
    return dict(pop=pop, M=M, t=t, D=D, rows=None if rows is None else len(rows), full_rank=ok)
if __name__ == '__main__':
    with Pool(9) as pl: res = pl.map(job, [(p, M, t) for p in POPS for M in MS for t in range(TRIALS)], chunksize=8)
    json.dump(res, open('data/dev_rep.json', 'w'))
    print(len(res), sum(r['rows'] == r['D'] and r['full_rank'] for r in res))

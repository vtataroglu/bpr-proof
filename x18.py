"""X18: all construction methods on the same boundary instances, with wall time (a = 0, k = 120, D = 24).
LT instances of X6 (x5.instance) and uniform instances of X13 (x1.instance 'L3'). Methods: full hitting,
REP one pass, direct packet search without representatives (e1.search_binary, up to 4096 random packets per
step), restarted REP and sequence search (X10, at most 20000 attempts). One worker process per instance,
nine in parallel; times are wall seconds of the method alone. Writes data/x18.json."""
import json, random, time
from multiprocessing import Pool
import x1, x5, x10, e1
from rep import design, design_fh
MS = (88, 96, 97, 98, 104, 112)
def job(arg):
    ens, M, t = arg
    nulls = x5.instance('eq', 24, M, t) if ens == 'LT' else x1.instance('L3', M, t)[0]
    rec = dict(ens=ens, M=M, t=t)
    def timed(name, f):
        t0 = time.perf_counter(); ok = f(); rec[name] = bool(ok); rec[name + '_sec'] = round(time.perf_counter() - t0, 4)
    timed('fh', lambda: len(design_fh(nulls, 120, 0) or []) == 24)
    timed('rep', lambda: len(design(nulls, 120, 0, random.Random(t if ens == 'LT' else 1000 * t))[0] or []) == 24)
    timed('direct', lambda: e1.search_binary(nulls, 0, e1.rng('R29', 'X18', ens, M, t)) == 24)
    timed('rs', lambda: x10.rs(nulls, 7000 + t)[0])
    timed('bt', lambda: x10.bt(nulls, 7000 + t)[0])
    return rec
def median(v):
    v = sorted(v); h = len(v) // 2
    return v[h] if len(v) % 2 else (v[h - 1] + v[h]) / 2
if __name__ == '__main__':
    with Pool(9) as pl: R = pl.map(job, [(ens, M, t) for ens in ('LT', 'UN') for M in MS for t in range(50)], chunksize=1)
    json.dump(R, open('data/x18.json', 'w'))
    for ens in ('LT', 'UN'):
        for M in MS:
            S = [r for r in R if (r['ens'], r['M']) == (ens, M)]
            print(ens, M, ' '.join('%s %d (%.3fs)' % (m, sum(r[m] for r in S), median([r[m + '_sec'] for r in S])) for m in ('fh', 'rep', 'direct', 'rs', 'bt')))

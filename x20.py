"""X20: direct search, restarted REP and sequence search under one common wall time budget of T seconds per
instance and method (a = 0, k = 120, D = 24), on the boundary instances with M in {98, 104, 112} of X18
(LT and uniform). Each method runs until it finds D packets or the budget ends; the time to success is
recorded. Direct search is repeated with fresh random streams. Restarts and sequence search are those of
X10 with the attempt limit replaced by the deadline. Three worker processes, so that timings are not
disturbed by oversubscription. Writes data/x20.json."""
import json, random, time
from multiprocessing import Pool
import x1, x5, x10, e1
T = 10.0
class Deadline(Exception): pass
def direct(nulls, seed, end):
    j = 0
    while time.perf_counter() < end:
        if e1.search_binary(nulls, 0, e1.rng('R29', 'X20', seed, j)) == 24: return True
        j += 1
    return False
def with_deadline(f, nulls, seed, end):
    """Runs x10.rs or x10.bt with the attempt budget replaced by the deadline."""
    old_B = x10.B; x10.B = 10 ** 12; orig = x10.children
    def children(N, rnd, used, want):
        if time.perf_counter() > end: raise x10.Budget
        return orig(N, rnd, used, want)
    x10.children = children
    try: return f(nulls, seed)[0]
    finally: x10.children = orig; x10.B = old_B
def job(arg):
    ens, M, t = arg
    nulls = x5.instance('eq', 24, M, t) if ens == 'LT' else x1.instance('L3', M, t)[0]; rec = dict(ens=ens, M=M, t=t)
    for name, run in (('direct', lambda end: direct(nulls, (ens, M, t), end)), ('rs', lambda end: with_deadline(x10.rs, nulls, 7000 + t, end)), ('bt', lambda end: with_deadline(x10.bt, nulls, 7000 + t, end))):
        t0 = time.perf_counter(); ok = run(t0 + T); el = time.perf_counter() - t0
        rec[name] = el if ok and el <= T else None           # unrounded; a completion after the deadline does not count
    return rec
if __name__ == '__main__':
    with Pool(3) as pl: R = pl.map(job, [(ens, M, t) for ens in ('LT', 'UN') for M in (98, 104, 112) for t in range(50)], chunksize=1)
    json.dump(dict(T=T, rows=R), open('data/x20.json', 'w'))
    for ens in ('LT', 'UN'):
        for M in (98, 104, 112):
            S = [r for r in R if (r['ens'], r['M']) == (ens, M)]
            print(ens, M, ' | '.join('%s within 0.1/1/3/10 s: %s' % (m, [sum(r[m] is not None and r[m] <= c for r in S) for c in (0.1, 1, 3, 10)]) for m in ('direct', 'rs', 'bt')))

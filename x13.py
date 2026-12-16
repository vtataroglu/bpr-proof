"""X13: sequence search (BT) and restarted REP (RS) of X10 on uniform row spaces near the boundary
(ensemble L3 of X1, k = 120, D = 24, a = 0, new cells), with one pass REP and wall time; and the one
instance of X5 (D = 12, M = 16, t = 29) on which REP needed 13 packets. Writes data/x13.json."""
import json, random, time
from multiprocessing import Pool
import x1, x5, x10
from rep import design, par
def verify(nulls, rows, a=0):
    """Deficits after the packets, computed from the original null spaces."""
    out = []
    for nb in nulls:
        img = [sum(par(w & v) << s for s, v in enumerate(nb)) for w in rows]; piv = {}
        for v in img:
            while v:
                p = v.bit_length() - 1
                if p in piv: v ^= piv[p]
                else: piv[p] = v; break
        out.append(len(nb) - len(piv))
    return max(out) <= a
def bt_rows(nulls, seed, D):
    """x10.bt, returning the packets."""
    rnd = random.Random(seed); used = [0]; rows = []
    def dfs(N, depth):
        if not any(N): return True
        if depth == D: return False
        for w in x10.children(N, rnd, used, x10.C):
            rows.append(w)
            if dfs(x10.apply(N, w), depth + 1): return True
            rows.pop()
        return False
    try: ok = dfs([list(n) for n in nulls], 0)
    except x10.Budget: ok = False
    return ok, used[0], list(rows)
def job(arg):
    M, t = arg; nulls, k, D, j = x1.instance('L3', M, t)
    rows, _ = design(nulls, k, 0, random.Random(1000 * t))
    t0 = time.perf_counter(); ok, used, pk = bt_rows(nulls, 7000 + t, D); tb = time.perf_counter() - t0
    assert not ok or (len(pk) == D and verify(nulls, pk))
    t0 = time.perf_counter(); r = x10.rs(nulls, 7000 + t); tr = time.perf_counter() - t0
    return dict(M=M, t=t, rep=None if rows is None else len(rows), bt=ok, bt_used=used, bt_sec=round(tb, 2), rs=r[0], rs_used=r[1], rs_sec=round(tr, 2))
if __name__ == '__main__':
    out = {}
    nulls = x5.instance('eq', 12, 16, 29); x10.D = 12
    ok, used, pk = bt_rows(nulls, 0, 12); assert ok and len(pk) == 12 and verify(nulls, pk)
    out['exception'] = dict(D=12, M=16, t=29, bt=ok, attempts=used, packets=pk, rs=[x10.rs(nulls, s)[0] for s in range(3)])
    print('exception', ok, used, out['exception']['rs']); x10.D = 24
    with Pool(9) as pl: out['uniform'] = pl.map(job, [(M, t) for M in (88, 96, 97, 98, 104, 112) for t in range(50)], chunksize=1)
    json.dump(out, open('data/x13.json', 'w'))
    for M in (88, 96, 97, 98, 104, 112):
        S = [r for r in out['uniform'] if r['M'] == M]; med = lambda v: sorted(v)[len(v) // 2]   # upper middle value; x18.py has the conventional median and supersedes these times
        print(M, 'REP', sum(r['rep'] == 24 for r in S), 'RS', sum(r['rs'] for r in S), 'BT', sum(r['bt'] for r in S), 'median s BT %.2f RS %.2f' % (med([r['bt_sec'] for r in S]), med([r['rs_sec'] for r in S])))

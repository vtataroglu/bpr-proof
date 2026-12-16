"""X9: how REP found its packets on the boundary instances of X6 (same instances, same seeds, a = 0).
Each packet is classed as: ind (consistent system, representatives linearly independent), dep (consistent
system, representatives dependent) or fb (greedy fallback). Writes data/x9.json."""
import json, random
from multiprocessing import Pool
import x5
from rep import solve, rand_vec, packet, par
def rank(vs):
    piv = {}
    for v in vs:
        while v:
            p = v.bit_length() - 1
            if p in piv: v ^= piv[p]
            else: piv[p] = v; break
    return len(piv)
def traced(nulls, k, rnd, tries=24):
    """rep.design with a = 0 and the same random stream, recording the kind of every packet."""
    N = [list(n) for n in nulls]; D = max(len(n) for n in N); cap = D + 16; kinds = []; active = []
    while True:
        act = [i for i in range(len(N)) if len(N[i]) > 0]
        if not act or len(kinds) >= cap: return kinds, active
        best = bestu = None; kind = 'fb'
        if len(act) <= k:
            for t in range(tries):
                vs = [N[i][0] if t == 0 else rand_vec(N[i], rnd) for i in act]; w = solve(vs)
                if w is not None:
                    best, bestu = w, 0; kind = 'ind' if rank(vs) == len(vs) else 'dep'; break
        if best is None:
            base = sorted(act, key=lambda i: (len(N[i]), i))
            for t in range(tries):
                order = base if t == 0 else sorted(act, key=lambda i: (len(N[i]), rnd.random()))
                if t:
                    for i in act: rnd.shuffle(N[i])
                w, uns = packet(N, order)
                if bestu is None or len(uns) < bestu: best, bestu = w, len(uns)
                if bestu == 0: break
        kinds.append(kind + ('' if bestu == 0 else '!')); active.append(len(act)); w = best
        for i in range(len(N)):
            hit = [v for v in N[i] if par(v & w)]
            if hit:
                p = hit[0]; N[i] = [v ^ p if par(v & w) else v for v in N[i] if v != p]
def job(arg):
    M, t = arg
    kinds, active = traced(x5.instance('eq', 24, M, t), 120, random.Random(t))
    return dict(M=M, t=t, rows=len(kinds), kinds=kinds)
if __name__ == '__main__':
    with Pool(9) as pl: R = pl.map(job, [(M, t) for M in (64, 88, 96, 97, 98, 104, 112) for t in range(50)], chunksize=2)
    json.dump(R, open('data/x9.json', 'w'))
    old = {(x['M'], x['t']): x['rep'] for x in json.load(open('data/x6.json'))['boundary']}
    assert all(old[(r['M'], r['t'])] == r['rows'] for r in R if (r['M'], r['t']) in old)
    for M in (64, 88, 96, 97, 98, 104, 112):
        S = [r for r in R if r['M'] == M]; ok = [r for r in S if r['rows'] == 24]
        c = lambda rs, kind, sl: sum(x.rstrip('!') == kind for r in rs for x in r['kinds'][sl])
        print(M, 'success', len(ok), '| all packets ind/dep/fb', [c(S, kd, slice(None)) for kd in ('ind', 'dep', 'fb')],
              '| last 4 of first 24', [c(S, kd, slice(20, 24)) for kd in ('ind', 'dep', 'fb')],
              '| successes: last 4', [c(ok, kd, slice(20, 24)) for kd in ('ind', 'dep', 'fb')],
              '| successful with all 24 ind', sum(all(x == 'ind' for x in r['kinds']) for r in ok))

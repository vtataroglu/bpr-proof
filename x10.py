"""X10: a baseline of another kind on the boundary instances of X6 (a = 0, k = 120, D = 24).
BT: depth first search over whole packet sequences. A node holds the packets chosen so far; its children are
up to C distinct packets that serve every active receiver, found by the two passes of REP with fresh random
draws; a node without such a packet is abandoned and the search returns to its parent.
RS: a restarted variant of REP: the two passes are run again from the first packet, on one continuing random
stream and with shuffled copies of the bases, as soon as no packet serves all active receivers. Both stop after B
attempts (linear solves or greedy passes); equal attempt counts are not equal work, see X20 for a common wall
time budget. Writes data/x10.json."""
import json, random
from multiprocessing import Pool
import x5
from rep import solve, rand_vec, packet, par
B, C, TRIES, K, D = 20000, 3, 24, 120, 24
def apply(N, w):
    out = []
    for nb in N:
        hit = [v for v in nb if par(v & w)]
        if hit:
            p = hit[0]; nb = [v ^ p if par(v & w) else v for v in nb if v != p]
        out.append(nb)
    return out
class Budget(Exception): pass
def children(N, rnd, used, want):
    """Up to `want` distinct packets that serve every active receiver."""
    act = [i for i in range(len(N)) if N[i]]; found = []
    def spend():
        used[0] += 1
        if used[0] > B: raise Budget
    if len(act) <= K:
        for t in range(TRIES):
            spend(); w = solve([N[i][0] if t == 0 else rand_vec(N[i], rnd) for i in act])
            if w is not None and w not in found:
                found.append(w)
                if len(found) == want: return found
    base = sorted(act, key=lambda i: (len(N[i]), i))
    for t in range(TRIES):
        order = base if t == 0 else sorted(act, key=lambda i: (len(N[i]), rnd.random()))
        M2 = [list(nb) for nb in N]
        if t:
            for i in act: rnd.shuffle(M2[i])
        spend(); w, uns = packet(M2, order)
        if not uns and w not in found:
            found.append(w)
            if len(found) == want: return found
    return found
def bt(nulls, seed):
    rnd = random.Random(seed); used = [0]
    def dfs(N, depth):
        if not any(N): return True
        if depth == D: return False
        for w in children(N, rnd, used, C):
            if dfs(apply(N, w), depth + 1): return True
        return False
    try: ok = dfs([list(n) for n in nulls], 0)
    except Budget: ok = False
    return ok, used[0]
def rs(nulls, seed):
    rnd = random.Random(seed); used = [0]
    try:
        while True:
            N = [list(n) for n in nulls]; depth = 0
            while any(N) and depth < D:
                c = children(N, rnd, used, 1)
                if not c: break
                N = apply(N, c[0]); depth += 1
            if not any(N): return True, used[0]
    except Budget: return False, used[0]
def job(arg):
    M, t = arg; nulls = x5.instance('eq', 24, M, t)
    b = bt(nulls, 7000 + t); r = rs(nulls, 7000 + t)
    return dict(M=M, t=t, bt=b[0], bt_used=b[1], rs=r[0], rs_used=r[1])
if __name__ == '__main__':
    with Pool(9) as pl: R = pl.map(job, [(M, t) for M in (96, 97, 98, 104, 112, 120) for t in range(50)], chunksize=1)
    json.dump(dict(B=B, C=C, rows=R), open('data/x10.json', 'w'))
    for M in (96, 97, 98, 104, 112, 120):
        S = [r for r in R if r['M'] == M]
        print(M, 'BT', sum(r['bt'] for r in S), 'RS', sum(r['rs'] for r in S), 'both', sum(r['bt'] and r['rs'] for r in S),
              'only BT', sum(r['bt'] and not r['rs'] for r in S), 'only RS', sum(r['rs'] and not r['bt'] for r in S))

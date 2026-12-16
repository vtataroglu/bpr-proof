"""X3: simulation of the concatenated binary code (inner REP, a1 = 0; outer r in {2,3})."""
import json, math, random
import numpy as np
from multiprocessing import Pool
import x1, outer, e2
from rep import design as rep_design
A2, TRIALS, INST = 2, 20000, 10
def par(x): return bin(x).count('1') & 1
def rank(vs):
    b = {}; r = 0
    for v in vs:
        while v:
            p = v.bit_length() - 1
            if p in b: v ^= b[p]
            else:
                b[p] = v; r += 1; break
    return r
def gf2_inv(B):
    r = len(B); A = [row[:] + [1 if i == j else 0 for j in range(r)] for i, row in enumerate(B)]
    for c in range(r):
        p = next(i for i in range(c, r) if A[i][c]); A[c], A[p] = A[p], A[c]
        for i in range(r):
            if i != c and A[i][c]: A[i] = [x ^ y for x, y in zip(A[i], A[c])]
    return [row[r:] for row in A]
def parity_rows(cols, r):
    """cols: list of r-bit column tuples in transmission order; the last r must be independent.
    Returns P (r x kappa) with H [I; P] = 0."""
    kap = len(cols) - r
    B = [[cols[kap + j][i] for j in range(r)] for i in range(r)]; Bi = gf2_inv(B)
    return [[sum(Bi[j][i] & cols[t][i] for i in range(r)) & 1 for t in range(kap)] for j in range(r)]
def columns(r, n, lam, e, M):
    """Column directions in transmission order (information positions first, parity last)."""
    if r == 2:
        g = e2.select(n, A2, 2, e, lam, M)                       # least risk, then least expected remainder
        rest = e2.balanced(n - g, 2)
        cols = [(0, 1)] * (g - 1) + [(1, 0)] * rest[0] + [(1, 1)] * rest[1]
        other = (1, 0) if rest[0] else (1, 1); cols.remove(other)
        return cols + [other, (0, 1)], g
    pts, dim, inc, mu = outer.lattice(2, r); m = outer.design(2, r, n, A2)
    allc = [pts[i] for i in range(len(pts)) for _ in range(m[i])]
    basis = []; b = {}
    for c in allc:
        v = sum(x << i for i, x in enumerate(c));
        w = v
        while w:
            p = w.bit_length() - 1
            if p in b: w ^= b[p]
            else:
                b[p] = w; basis.append(c); break
        if len(basis) == r: break
    for c in basis: allc.remove(c)
    return allc + basis, None
def job(arg):
    M, e, r, lam, burst, t = arg
    nulls, k, D, j = x1.instance('L1', M, t)
    L, missed = rep_design(nulls, k, 0, random.Random(1000 * t)); assert len(L) == D
    n = D + r; cols, g = columns(r, n, lam, e, M); P = parity_rows(cols, r)
    code = list(L)
    for j_ in range(r):
        v = 0
        for i in range(D):
            if P[j_][i]: v ^= L[i]
        code.append(v)
    img = [[sum(par(w & v) << s for s, v in enumerate(nl)) for w in code] for nl in nulls]
    assert all(rank(im) == D for im in img)
    g_ = x1.rng('R27', 'X3', M, e, r, lam, burst, t); fails = 0
    pgb = e * 0.5 / (1 - e)
    for _ in range(TRIALS):
        slots = n - 1 if (lam > 0 and g_.random() < lam) else n
        if burst:
            u = g_.random((M, slots)); lost = np.zeros((M, slots), bool); state = g_.random(M) < e
            for s in range(slots):
                lost[:, s] = state
                state = np.where(state, u[:, s] >= 0.5, u[:, s] < pgb)
        else:
            lost = g_.random((M, slots)) < e
        cnt = lost.sum(axis=1) + (n - slots)
        bad = False
        for i in np.nonzero(cnt > A2)[0]:
            if D - rank([img[i][s] for s in range(slots) if not lost[i, s]]) > A2:
                bad = True; break
        fails += bad
    if r == 2:
        pe, pl = e2.single(n, A2, 2, e, g)
    else:
        m = outer.design(2, r, n, A2); pl = outer.fail_prob(2, r, m, A2, e); pe = pl
    exact = lam * (1 - (1 - pe) ** M) + (1 - lam) * (1 - (1 - pl) ** M)
    return dict(M=M, e=e, r=r, lam=lam, burst=burst, t=t, n=n, fails=fails, trials=TRIALS, exact=exact)
if __name__ == '__main__':
    conds = [(M, e, r, lam, False) for M in (16, 64) for e in (0.05, 0.10) for r, lam in ((2, 0.0), (2, 0.1), (3, 0.0))]
    conds += [(M, e, 2, 0.0, True) for M in (16, 64) for e in (0.05, 0.10)]
    args = [c + (t,) for c in conds for t in range(INST)]
    with Pool(9) as pl, open('data/x3.jsonl', 'w') as f:
        for rec in pl.imap_unordered(job, args, chunksize=1):
            f.write(json.dumps(rec) + '\n'); f.flush()
    R = [json.loads(l) for l in open('data/x3.jsonl')]
    for c in conds:
        S = [x for x in R if (x['M'], x['e'], x['r'], x['lam'], x['burst']) == c]
        f = sum(x['fails'] for x in S); n = sum(x['trials'] for x in S); ph = f / n
        se = math.sqrt(ph * (1 - ph) / n)
        print(c, 'est %.4f +- %.4f' % (ph, 1.96 * se), 'exact %.4f' % S[0]['exact'], 'z %.2f' % ((ph - S[0]['exact']) / se if se else 0))

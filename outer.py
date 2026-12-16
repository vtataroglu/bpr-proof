"""Outer code with r redundant packets over GF(q), q in {2, 4}: exact failure probability from the
subspace lattice of F_q^r, expected remaining dimension, and a local search over column multiplicities."""
import itertools, math
from functools import lru_cache
import numpy as np
MUL4 = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
def smul(q, c, v): return v if q == 2 else tuple(MUL4[c][x] for x in v)
def vadd(u, v): return tuple(a ^ b for a, b in zip(u, v))
@lru_cache(None)
def lattice(q, r):
    """Points of PG(r-1,q); subspaces as point-incidence rows with dimensions; Moebius matrix."""
    vecs = [v for v in itertools.product(range(q), repeat=r)]
    zero = tuple([0] * r)
    pts = [v for v in vecs if v != zero and next(x for x in v if x) == 1]
    def span(S, v):
        out = set(S)
        for c in range(1, q):
            cv = smul(q, c, v); out |= {vadd(s, cv) for s in S}
        return frozenset(out)
    subs = {frozenset([zero])}; frontier = [frozenset([zero])]
    while frontier:
        new = []
        for S in frontier:
            for v in pts:
                if v not in S:
                    T = span(S, v)
                    if T not in subs: subs.add(T); new.append(T)
        frontier = new
    subs = sorted(subs, key=lambda S: (len(S), sorted(S)))
    dim = np.array([round(math.log(len(S), q)) for S in subs])
    inc = np.array([[1 if p in S else 0 for p in pts] for S in subs], np.int64)
    n = len(subs); mu = np.zeros((n, n))
    for i, S in enumerate(subs):
        for j, T in enumerate(subs):
            if T <= S:
                d = dim[i] - dim[j]; mu[i, j] = (-1) ** d * q ** (d * (d - 1) // 2)
    return pts, dim, inc, mu
COMB = np.array([[math.comb(n, j) if j <= n else 0 for j in range(90)] for n in range(90)], dtype=float)
def exact_counts(q, r, m, jmax):
    """X[j][s]: number of j-sets of columns whose span is exactly subspace s, for j <= jmax."""
    pts, dim, inc, mu = lattice(q, r)
    mS = inc @ np.asarray(m, np.int64)
    with np.errstate(all='ignore'):
        return dim, [mu @ COMB[mS, j] for j in range(jmax + 1)]
def fail_prob(q, r, m, a2, e):
    """Probability that more than a2 dimensions remain (all n packets sent, i.i.d. loss e)."""
    n = int(sum(m)); dim, X = exact_counts(q, r, m, min(n, r + a2))
    p = sum(math.comb(n, j) * e ** j * (1 - e) ** (n - j) for j in range(r + a2 + 1, n + 1))
    for j in range(a2 + 1, min(n, r + a2) + 1):
        bad = X[j][dim < j - a2].sum()
        p += bad * e ** j * (1 - e) ** (n - j)
    return p
def expected_dim(q, r, m, e):
    """Expected remaining dimension E[|E| - rank H_E]."""
    n = int(sum(m)); dim, X = exact_counts(q, r, m, n); tot = 0.0
    for j in range(1, n + 1):
        tot += e ** j * (1 - e) ** (n - j) * (j * math.comb(n, j) - float((dim * X[j]).sum()))
    return tot
def lex_key(q, r, m, a2):
    n = int(sum(m)); dim, X = exact_counts(q, r, m, min(n, r + a2))
    return tuple(round(float(X[j][dim < j - a2].sum())) for j in range(a2 + 2, min(n, r + a2) + 1))
@lru_cache(None)
def design(q, r, n, a2):
    """Column multiplicities minimising the failing-pattern counts lexicographically (local search)."""
    pts, dim, inc, mu = lattice(q, r); P = len(pts)
    m = [n // P + (1 if i < n % P else 0) for i in range(P)]
    if n < P:                                   # prefer a basis first when few columns are available
        order = [pts.index(tuple(1 if i == j else 0 for i in range(r))) for j in range(r)]
        order += [i for i in range(P) if i not in order]; m = [0] * P
        for i in order[:n]: m[i] = 1
    best = lex_key(q, r, tuple(m), a2); improved = True; sweeps = 0
    while improved and sweeps < 6:
        improved = False; sweeps += 1
        for a in range(P):
            if m[a] == 0: continue
            for b in range(P):
                if a == b or m[a] == 0: continue
                m[a] -= 1; m[b] += 1
                key = lex_key(q, r, tuple(m), a2)
                if key < best:
                    best = key; improved = True; continue
                m[a] += 1; m[b] -= 1
    if q == 2 and n >= r:                       # the parity check matrix must have rank r
        b = {}
        for i in range(P):
            v = sum(x << s for s, x in enumerate(pts[i])) if m[i] else 0
            while v:
                p_ = v.bit_length() - 1
                if p_ in b: v ^= b[p_]
                else: b[p_] = v; break
        assert len(b) == r, 'parity check matrix of deficient rank'
    if q == 4 and n >= r:
        # A span is proper exactly when it lies in a hyperplane.
        assert all(int(row @ m) < n for row in inc[dim == r-1]), 'deficient rank over GF(4)'
    return tuple(m)
def tail(t, h, e): return sum(math.comb(t, j) * e ** j * (1 - e) ** (t - j) for j in range(h + 1, t + 1))
def group(p, M): return 1 - (1 - p) ** M
def min_budget(q, r, n, e, M, eta, kappa):
    """Smallest a2 < kappa meeting the target, or None. q = 0 stands for the counting limit."""
    for a2 in range(kappa):
        p = tail(n, r + a2, e) if q == 0 else fail_prob(q, r, design(q, r, n, a2), a2, e)
        if group(p, M) <= eta: return a2
    return None
if __name__ == '__main__':
    # self-test against brute force
    import random
    rnd = random.Random(3)
    for q, r in ((2, 2), (2, 3), (2, 4), (4, 2), (4, 3)):
        pts, dim, inc, mu = lattice(q, r)
        for _ in range(6):
            n = rnd.randrange(r + 1, 11); cols = [rnd.randrange(len(pts)) for _ in range(n)]
            m = [cols.count(i) for i in range(len(pts))]; a2 = rnd.randrange(0, 3); e = 0.1
            def rank(E):
                S = frozenset([tuple([0] * r)])
                d = 0
                for i in E:
                    v = pts[cols[i]]
                    if v not in S:
                        new = set(S)
                        for c in range(1, q): new |= {vadd(s, smul(q, c, v)) for s in S}
                        S = frozenset(new); d += 1
                return d
            bp = 0.0; be = 0.0
            for j in range(n + 1):
                for E in itertools.combinations(range(n), j):
                    rk = rank(E)
                    if j - rk > a2: bp += e ** j * (1 - e) ** (n - j)
                    be += (j - rk) * e ** j * (1 - e) ** (n - j)
            assert abs(bp - fail_prob(q, r, m, a2, e)) < 1e-12 and abs(be - expected_dim(q, r, m, e)) < 1e-10, (q, r, n)
        print('lattice formula agrees with brute force for q=%d r=%d (%d subspaces)' % (q, r, len(dim)))

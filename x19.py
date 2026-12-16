"""X19: integer validation of the outer codes of the equal length table (D = 24, r = n - 24, binary) and of
the designs simulated in X3. For every set of a2 + 1 to r + a2 lost columns (smaller sets cannot fail) the rank over F_2 is computed
directly; the numbers of failing sets per size are compared with outer.exact_counts (floating point
Moebius sums), and the rank of the parity check matrix is checked. Writes data/x19.json."""
import itertools, json
import numpy as np
import outer
def rank(vs):
    b = {}
    for v in vs:
        while v:
            p = v.bit_length() - 1
            if p in b: v ^= b[p]
            else: b[p] = v; break
    return len(b)
def check(r, n, a2):
    pts, dim, inc, mu = outer.lattice(2, r); m = outer.design(2, r, n, a2)
    cols = [sum(x << i for i, x in enumerate(pts[i])) for i in range(len(pts)) for _ in range(m[i])]
    assert len(cols) == n and rank(cols) == r
    d, X = outer.exact_counts(2, r, m, r + a2); rows = []
    for j in range(a2 + 1, r + a2 + 1):
        direct = sum(1 for E in itertools.combinations(cols, j) if j - rank(E) > a2)
        fl = float(X[j][d < j - a2].sum()); assert abs(fl - direct) < 1e-6, (r, n, a2, j, fl, direct)
        rows.append((j, direct))
    return dict(r=r, n=n, a2=a2, multiplicities=[int(x) for x in m], rank=r, failing_sets=rows)
if __name__ == '__main__':
    out = [check(c['r'], c['n'], c['a2_bin']) for c in json.load(open('data/x2c.json')) if c['r'] >= 2] + [check(3, 27, 2), check(2, 26, 2)]
    json.dump(out, open('data/x19.json', 'w'), indent=1)
    for o in out: print(o)

# Independent check of expected remainders and selector agreement
def expected_remainder(cols, e):
    """E[|E| - rank H_E] with exact rationals: the lost columns are processed one at a time and the
    distribution of their span is tracked (a Markov chain on the subspaces of F_2^r)."""
    from fractions import Fraction as F
    e = F(str(e)); dist = {frozenset([0]): F(1)}
    for c in cols:
        new = {}
        for S, p in dist.items():
            new[S] = new.get(S, 0) + p * (1 - e)
            S2 = S if c in S else frozenset(S | {s ^ c for s in S}); new[S2] = new.get(S2, 0) + p * e
        dist = new
    return len(cols) * e - sum(p * (len(S).bit_length() - 1) for S, p in dist.items())
def check_remainders():
    import e2, x5
    from fractions import Fraction as F
    out = {}
    X2C = json.load(open('data/x2c.json')); rows = []
    for c in X2C:
        if c['r'] < 2: continue
        pts, dim, inc, mu = outer.lattice(2, c['r']); m = outer.design(2, c['r'], c['n'], c['a2_bin'])
        cols = [sum(x << i for i, x in enumerate(pts[i])) for i in range(len(pts)) for _ in range(m[i])]
        ex = expected_remainder(cols, 0.05); assert abs(float(ex) - c['Edim_bin']) < 1e-12, (c['n'], float(ex), c['Edim_bin'])
        rows.append(dict(n=c['n'], r=c['r'], exact=float(ex), recorded=c['Edim_bin']))
    out['expected_remainder'] = rows
    # the r = 2 code of the equal length table against the shared selector (n = 26, a2 = 4, lambda = 0)
    g0 = e2.select(26, 4, 2, 0.05, 0.0, 16); ms = sorted([g0] + e2.balanced(26 - g0, 2)); assert ms == sorted(int(x) for x in outer.design(2, 2, 26, 4)) == [8, 9, 9]
    out['equal_length_r2'] = dict(g0=g0, multiset=ms)
    # the ten unequal deficit instances of X6: old rule (least risk, smallest g0) against the shared selector
    het = []
    for t in range(10):
        n = max(len(nb) for nb in x5.instance('nat', 0, 16, t)) + 2
        old = min(range(1, n), key=lambda g: e2.group(*e2.single(n, 2, 2, 0.05, g), 0.0, 16)); new = e2.select(n, 2, 2, 0.05, 0.0, 16)
        het.append(dict(t=t, n=n, old=old, new=new, same_multiset=sorted([old] + e2.balanced(n - old, 2)) == sorted([new] + e2.balanced(n - new, 2))))
    out['hetero'] = het
    # exact ordering where floating point risks round to one
    assert e2.select(6, 0, 2, 0.5, 0.9, 1000) == 2
    # a rational input below any fixed denominator bound is kept exactly
    assert e2.select(6, 0, 2, F(1, 10 ** 7), F(0), 1) == 2 and e2.select(6, 0, 2, 1e-7, 0.0, 1) == 2
    assert len(rows) == 3 and len(het) == 10
    return out
if __name__ == '__main__':
    extra = check_remainders(); print(extra)
    json.dump(dict(designs=json.load(open('data/x19.json')), **extra), open('data/x19.json', 'w'), indent=1)

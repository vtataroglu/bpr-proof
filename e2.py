"""E2: smallest private budget that meets a risk target after a lossy common phase. No sampling.
single, group, best and floor keep the arithmetic type of their inputs: exact with Fractions (x2.py part a, x17.py),
floating point with floats (x2d.py, x3.py, x6.py). select always compares exactly."""
import csv, math
from fractions import Fraction as F
C = lambda v, u: math.comb(v, u) if 0 <= u <= v else 0
def tail(t, h, e):
    return sum(C(t, j) * e ** j * (1 - e) ** (t - j) for j in range(h + 1, t + 1))
def balanced(total, parts):
    b, r = divmod(total, parts); return [b + 1] * r + [b] * (parts - r)
def single(n, a, q, e, g):
    """Early and late failure of one receiver with deficit D=n-2; last column in a class of size g."""
    rest = balanced(n - g, q)
    early = tail(n - 1, a + 1, e) + C(g - 1, a + 1) * e ** (a + 1) * (1 - e) ** (n - a - 2)
    late = tail(n, a + 2, e) + (C(g, a + 2) + sum(C(s, a + 2) for s in rest)) * e ** (a + 2) * (1 - e) ** (n - a - 2)
    return early, late
def group(pe, pl, lam, M):
    return lam * (1 - (1 - pe) ** M) + (1 - lam) * (1 - (1 - pl) ** M)
def best(n, a, q, e, lam, M):
    return min(group(*single(n, a, q, e, g), lam, M) for g in range(1, n))
def rational(x):
    """Fractions are kept exactly; a float is read as its shortest decimal representation (0.05 -> 1/20)."""
    return x if isinstance(x, F) else F(str(x))
def remainders(n, q, e, g0):
    """Expected remainder at the early and the late ending for r = 2 (nonzero columns, rank two)."""
    u = 1 - e; g = [g0] + balanced(n - g0, q)
    return (n - 1) * e - 1 + u ** (n - g0), n * e - 2 + 2 * u ** n + sum(u ** (n - x) - u ** n for x in g if x > 0)
def select(n, a, q, e, lam, M):
    """Size g0 of the direction of the last column: least group risk, then least expected remainder
    averaged over the endings, then smallest g0. The other q directions are balanced."""
    e, lam = rational(e), rational(lam)                  # exact comparison, also when the risks round to one
    best = None
    for g0 in range(1, n):
        ee, el = remainders(n, q, e, g0); key = (group(*single(n, a, q, e, g0), lam, M), lam * ee + (1 - lam) * el, g0)
        if best is None or key < best: best = key
    return best[2]
def floor(n, a, e, lam, M):
    return group(tail(n - 1, a + 1, e), tail(n, a + 2, e), lam, M)
if __name__ == '__main__':
    E = [F(1, 100), F(1, 20), F(1, 10)]; LAM = [F(0), F(1, 10)]; MS = [1, 16]; ETA = [F(1, 100), F(1, 1000)]; QS = [2, 4, 8, 256]
    rows = []
    for e in E:
        for lam in LAM:
            for M in MS:
                for eta in ETA:
                    for D in range(8, 65):
                        n = D + 2
                        af = next(a for a in range(D) if floor(n, a, e, lam, M) <= eta)
                        rec = dict(e=float(e), lam=float(lam), M=M, eta=float(eta), D=D, floor=af)
                        for q in QS:
                            rec['q%d' % q] = next(a for a in range(D) if best(n, a, q, e, lam, M) <= eta)
                        rows.append(rec)
    with open('data/e2.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('e lam M eta | D with a2>a256, a4>a256, a8>a256, a256>floor | max(a2-a256) | range of a256')
    for e in E:
        for lam in LAM:
            for M in MS:
                for eta in ETA:
                    R = [r for r in rows if (r['e'], r['lam'], r['M'], r['eta']) == (float(e), float(lam), M, float(eta))]
                    print(float(e), float(lam), M, float(eta), '|', sum(r['q2'] > r['q256'] for r in R), sum(r['q4'] > r['q256'] for r in R),
                          sum(r['q8'] > r['q256'] for r in R), sum(r['q256'] > r['floor'] for r in R), '|', max(r['q2'] - r['q256'] for r in R),
                          '|', min(r['q256'] for r in R), max(r['q256'] for r in R))

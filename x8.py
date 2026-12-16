"""X8: second moment bound of Theorem 2 with a private budget a >= 0 (uniform independent row spaces of dimension k-D).
Candidates are the spaces W of dimension l = D-a. beta_j = Pr[R avoids W' | R avoids W] for dim(W∩W') = j.
Exact rationals for beta_j and the pair counts, 200 digit decimals for the powers. Writes data/x8.json. No sampling."""
import itertools, json, math
from decimal import Decimal as Dm, getcontext
from fractions import Fraction as F
from x7 import gb
getcontext().prec = 200
def beta(k, D, a, j, q):
    l = D - a; rho = k - D
    return sum(F((-1) ** t * q ** (t * (t - 1) // 2), q ** ((l - j) * t)) * gb(l - j, t, q) * F(gb(rho, t, q), gb(k - l, t, q))
               for t in range(min(l - j, rho) + 1))
def beta_pos(k, D, a, j, q):
    """The same probability without alternating signs: condition on s = dim of the intersection of the image
    of R with the image of W' in the quotient by W; a uniform map from that s-space to W/J must be injective."""
    l = D - a; rho = k - D; d_ = l - j; m = k - l
    return sum(F(q ** ((rho - s) * (d_ - s)) * gb(d_, s, q) * gb(m - d_, rho - s, q), gb(m, rho, q)) *
               math.prod(F(q ** d_ - q ** u, q ** d_) for u in range(s)) for s in range(min(rho, d_) + 1))
def pieces(k, D, a, q):
    l = D - a; N = gb(k, l, q); pi = F(q ** (l * (k - D)) * gb(D, l, q), N)
    n = [q ** ((l - j) ** 2) * gb(l, j, q) * gb(k - l, l - j, q) for j in range(l + 1)]
    jmin = max(0, 2 * l - k)                               # smaller intersections do not occur
    b = [beta(k, D, a, j, q) if j >= jmin else F(0) for j in range(l + 1)]
    assert all(n[j] == 0 for j in range(jmin)) and all(b[j] == beta_pos(k, D, a, j, q) and 0 <= b[j] <= 1 for j in range(jmin, l + 1))
    assert sum(n) == N and b[l] == 1 and sum(x * y for x, y in zip(n, b)) == N * pi   # two exact identities
    return N, pi, n, b
d = lambda f: Dm(f.numerator) / Dm(f.denominator)
def bound(P, M):
    """(first moment upper bound, second moment lower bound) for M receivers."""
    N, pi, n, b = P
    EX = Dm(N) * d(pi) ** M; S = sum(Dm(nj) * d(bj) ** M for nj, bj in zip(n, b))
    return min(Dm(1), EX), EX / S
def centred(P, M):
    """E[X^2]/mu^2 - 1 as a sum of nonnegative terms, sum_j p_j (z_j^M - 1 - M (z_j - 1)), p_j = n_j/N, z_j = beta_j/pi."""
    N, pi, n, b_ = P; tot = Dm(0)
    for nj, bj in zip(n, b_):
        if nj:
            z = d(bj / pi); tot += d(F(nj, N)) * (z ** M - 1 - M * (z - 1))
    return tot
def search(P, f, lo, hi):
    """Smallest M in (lo, hi] with f(bound(P, M)) true; f is monotone."""
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if f(bound(P, mid)): hi = mid
        else: lo = mid
    return hi
def brute(k, D, a):
    """All subspaces of F_2^k: beta_j, the pair counts, and the exact probability for two receivers."""
    q = 2; l = D - a; rho = k - D
    def spaces(dim):
        S = set()
        for vs in itertools.combinations(range(1, 2 ** k), dim):
            sp = {0}
            for v in vs: sp |= {x ^ v for x in sp}
            if len(sp) == 2 ** dim: S.add(frozenset(sp))
        return list(S)
    Ws = spaces(l); Rs = spaces(rho); P = pieces(k, D, a, q); N, pi, n, b = P
    av = {W: frozenset(i for i, R in enumerate(Rs) if len(W & R) == 1) for W in Ws}
    ok = len(Ws) == N and all(F(len(av[W]), len(Rs)) == pi for W in Ws); W = Ws[0]; cnt = [0] * (l + 1)
    for W2 in Ws:
        j = len(W & W2).bit_length() - 1; cnt[j] += 1
        ok &= F(len(av[W] & av[W2]), len(av[W])) == b[j]
    ok &= cnt == n
    good = sum(1 for r1 in range(len(Rs)) for r2 in range(len(Rs)) if any(r1 in av[V] and r2 in av[V] for V in Ws))
    up, lowb = bound(P, 2); p = F(good, len(Rs) ** 2)
    ok &= float(lowb) <= float(p) + 1e-12 <= float(up) + 2e-12
    return bool(ok)
if __name__ == '__main__':
    out = dict(brute={'%d,%d,%d' % c: brute(*c) for c in ((4, 2, 1), (4, 3, 1), (5, 3, 1), (5, 4, 1), (5, 4, 2), (6, 4, 1), (6, 3, 1), (6, 4, 2), (5, 2, 0), (6, 3, 0))})
    print(out['brute']); assert all(out['brute'].values())
    k, D, q = 120, 24, 2; out.update(k=k, D=D, q=q, budgets={})
    for a in range(5):
        P = pieces(k, D, a, q); l = D - a
        if a == 0:
            assert all(P[3][j] == math.prod(F(q ** i - 1, q ** i) for i in range(1, D - j + 1)) for j in range(D + 1))
        mstar = (math.log(4) + l * (k - l) * math.log(q)) / -math.log(float(d(P[1])))
        top = int(mstar) + 400
        r = dict(pi=float(d(P[1])), Mstar=mstar,
                 mean_one=float((Dm(P[0]).ln() / -(d(P[1]).ln()))),                       # M with first moment equal to one
                 last_lower_ge_099=search(P, lambda u: u[1] < Dm('0.99'), 1, top) - 1,
                 last_lower_ge_09=search(P, lambda u: u[1] < Dm('0.9'), 1, top) - 1,
                 last_lower_ge_05=search(P, lambda u: u[1] < Dm('0.5'), 1, top) - 1,
                 first_upper_le_05=search(P, lambda u: u[0] <= Dm('0.5'), 1, top),
                 first_upper_le_01=search(P, lambda u: u[0] <= Dm('0.1'), 1, top),
                 first_upper_le_002=search(P, lambda u: u[0] <= Dm('0.02'), 1, top))
        r['at'] = {M: dict(upper=float(bound(P, M)[0]), lower=float(bound(P, M)[1]), one_minus_lower='%.3e' % (1 - bound(P, M)[1]))
                   for M in sorted({97, 128, 256, 512, 1200, r['last_lower_ge_09'], r['last_lower_ge_09'] + 1, r['first_upper_le_002']})}
        out['budgets'][a] = r; print(a, {x: y for x, y in r.items() if x != 'at'}); print('  ', r['at'])
    # the two evaluations of the second moment agree
    for a in range(5):
        P = pieces(k, D, a, q)
        for M in (512, 1200, out['budgets'][a]['last_lower_ge_09']):
            lb = bound(P, M)[1]; alt = 1 / (1 + centred(P, M)); assert abs(lb - alt) < Dm(10) ** -60, (a, M)
    out['centred_1200'] = '%.4e' % centred(pieces(k, D, 0, q), 1200); print('centred', out['centred_1200'])
    # short files, where small intersections do not occur
    for kk, DD, aa in ((4, 3, 0), (5, 4, 0), (6, 5, 1), (7, 5, 0)): pieces(kk, DD, aa, 2)
    # a = 0 window, consecutive M
    P = pieces(k, D, 0, q); out['window0'] = {M: [float(x) for x in bound(P, M)[::-1]] for M in range(1282, 1292)}
    print(out['window0'])
    json.dump(out, open('data/x8.json', 'w'), indent=1)

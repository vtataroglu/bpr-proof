"""X7: second moment bound for the existence of a binary (or q-ary) common code without budget.
Uniform independent row spaces of dimension k-D, a = 0. Writes data/x7.json. No sampling."""
import itertools, json, math
from decimal import Decimal as Dm, getcontext
from fractions import Fraction as F
getcontext().prec = 150
def gb(n, m, q):
    if m < 0 or m > n: return 0
    num = den = 1
    for i in range(m): num *= q ** (n - i) - 1; den *= q ** (i + 1) - 1
    return num // den
def pieces(k, D, q):
    """N candidates, pi, pair counts n_j by dim(W∩W')=j, pair factors c_j = prod_{i<=D-j}(1-q^-i)."""
    N = gb(k, D, q); pi = F(q ** (D * (k - D)), N)
    n = [q ** ((D - j) ** 2) * gb(D, j, q) * gb(k - D, D - j, q) for j in range(D + 1)]
    c = [math.prod(F(q ** i - 1, q ** i) for i in range(1, D - j + 1)) for j in range(D + 1)]
    assert sum(n) == N
    return N, pi, n, c
def bounds(k, D, q, Ms):
    N, pi, n, c = pieces(k, D, q); d = lambda f: Dm(f.numerator) / Dm(f.denominator)
    pid = d(pi); cd = [d(x) for x in c]; out = {}
    for M in Ms:
        EX = Dm(N) * pid ** M; S = sum(Dm(nj) * cj ** M for nj, cj in zip(n, cd))
        out[M] = (min(Dm(1), EX), EX / S)          # first moment upper bound, second moment lower bound
    return out
def brute(k, D):
    """Checks pair counts and pair probabilities over all subspaces of F_2^k."""
    vecs = range(1, 2 ** k)
    def span(g):
        S = {0}
        for x in g: S |= {s ^ x for s in S}
        return frozenset(S)
    def subs(d): return list({span(c) for c in itertools.combinations(vecs, d) if len(span(c)) == 2 ** d})
    Ws = subs(D); Rs = subs(k - D); N, pi, n, c = pieces(k, D, 2); W = Ws[0]; ok = len(Ws) == N
    for W2 in Ws:
        j = int(math.log2(len(W & W2)))
        ok &= F(sum(1 for R in Rs if len(R & W) == 1 and len(R & W2) == 1), len(Rs)) == pi * c[j]
    ok &= [sum(1 for W2 in Ws if len(W & W2) == 2 ** j) for j in range(D + 1)] == n
    # exact P(X > 0) for two receivers against the bounds
    good = sum(1 for R1 in Rs for R2 in Rs if any(len(R1 & V) == 1 and len(R2 & V) == 1 for V in Ws))
    b = bounds(k, D, 2, [2])[2]; p = F(good, len(Rs) ** 2)
    ok &= float(b[1]) <= float(p) + 1e-12 and float(p) <= float(b[0]) + 1e-12
    return ok, float(p), float(b[1]), float(b[0])
if __name__ == '__main__':
    out = dict(brute={('%d,%d' % kd): brute(*kd) for kd in ((4, 2), (5, 2), (5, 3), (6, 3))})
    print(out['brute']); assert all(v[0] for v in out['brute'].values())
    k, D, q = 120, 24, 2
    B = bounds(k, D, q, range(1, 1401))
    out['k'], out['D'], out['q'] = k, D, q
    out['table'] = {M: dict(upper=float(B[M][0]), lower=float(B[M][1]), one_minus_lower='%.3e' % (1 - B[M][1])) for M in (97, 128, 256, 512, 1200, 1280, 1285, 1286, 1287, 1288, 1290, 1300)}
    out['last_lower_ge_0.99'] = max(M for M in B if B[M][1] >= Dm('0.99'))
    out['last_lower_ge_0.9'] = max(M for M in B if B[M][1] >= Dm('0.9'))
    out['first_upper_le_0.1'] = min(M for M in B if B[M][0] <= Dm('0.1'))
    out['first_upper_le_0.01'] = min(M for M in B if B[M][0] <= Dm('0.01'))
    out['max_one_minus_lower_upto_512'] = '%.3e' % max(1 - B[M][1] for M in range(1, 513))
    out['max_one_minus_lower_upto_1200'] = '%.3e' % max(1 - B[M][1] for M in range(1, 1201))
    json.dump(out, open('data/x7.json', 'w'), indent=1)
    for kk, v in out.items():
        if kk != 'brute': print(kk, v)

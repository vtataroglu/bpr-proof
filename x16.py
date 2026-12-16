"""X16: numerical companion of Corollary 1 (fixed q, D, a; k grows). For each case: the limits b_j of beta_j,
the ratio of M0 to its asymptote l k ln q / (-ln pi_inf), and the two bounds at 0.9 M0 and 1.1 M0.
Same arithmetic as X8. Writes data/x16.json. No sampling."""
import json, math
from decimal import Decimal as Dm
from fractions import Fraction as F
import x8
def limits(q, D, a):
    l = D - a
    b = [math.prod(F(q ** i - 1, q ** i) for i in range(a + 1, a + l - j + 1)) for j in range(l + 1)]
    pinf = b[0]; c = [-math.log(1 - q ** -i) for i in range(D + 1) if i] ; c = [None] + c
    lam = [sum(c[i] for i in range(D - j + 1, D + 1)) / sum(c[i] for i in range(a + 1, D + 1)) for j in range(l + 1)]
    assert all(lam[j] <= j / l + 1e-15 for j in range(l + 1)) and all(lam[j] < j / l for j in range(1, l))
    return b, pinf, lam
if __name__ == '__main__':
    out = []
    for q, D, a in ((2, 6, 0), (2, 6, 2), (4, 4, 1)):
        b, pinf, lam = limits(q, D, a); l = D - a
        for k in (24, 48, 96, 192, 384):
            P = x8.pieces(k, D, a, q); m0 = float(Dm(P[0]).ln() / -(x8.d(P[1]).ln())); asym = l * k * math.log(q) / -math.log(float(pinf))
            err = max(float(abs(P[3][j] / b[j] - 1)) for j in range(max(0, 2 * l - k), l + 1))      # rational difference first
            lo = float(x8.bound(P, int(0.9 * m0))[1]); up = float(x8.bound(P, math.ceil(1.1 * m0))[0])
            r = dict(q=q, D=D, a=a, k=k, M0=m0, ratio=m0 / asym, beta_err=err, lower_09=lo, upper_11=up); out.append(r); print(r)
    json.dump(out, open('data/x16.json', 'w'), indent=1)

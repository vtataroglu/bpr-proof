"""X14: the first moment bound and the second moment bound of Theorem 2 for other file lengths, deficit ratios and one field of
four elements (a = 0 and a = 1). Same arithmetic as X8. Writes data/x14.json. No sampling."""
import json, math
from decimal import Decimal as Dm
import x8
CASES = [(2, 60, 12), (2, 120, 12), (2, 120, 24), (2, 120, 48), (2, 240, 48), (4, 120, 24)]
if __name__ == '__main__':
    out = []
    for q, k, D in CASES:
        for a in (0, 1):
            P = x8.pieces(k, D, a, q); m0 = float(Dm(P[0]).ln() / -(x8.d(P[1]).ln())); top = int(m0) + 2000
            lo = x8.search(P, lambda u: u[1] < Dm('0.99'), 1, top) - 1; hi = x8.search(P, lambda u: u[0] <= Dm('0.02'), 1, top)
            worst = math.ceil((q ** (k - D + a + 1) - 1) / (q ** (k - D) - 1)) - 1 if k - D < 60 else q ** (a + 1)
            r = dict(q=q, k=k, D=D, a=a, M0=m0, lower099=lo, upper002=hi, worst=worst, gap_low=m0 - lo, gap_up=hi - m0, lower_at_lo=float(x8.bound(P, lo)[1]))
            out.append(r); print(r)
    json.dump(out, open('data/x14.json', 'w'), indent=1)

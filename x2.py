"""X2: outer code with general r, fixed common length, choice of a1, and cost."""
import csv, json, math, sys
from fractions import Fraction as F
from multiprocessing import Pool
import outer
from outer import min_budget, design, fail_prob, expected_dim, tail, group
import e2
def a1_min(q, M):
    a = 0
    while q ** (a + 1) < M: a += 1
    return a
def part_b(arg):
    r, D, e, M, eta = arg
    n = D + r; rec = dict(r=r, D=D, e=e, M=M, eta=eta)
    rec['lim'] = min_budget(0, r, n, e, M, eta, D)
    rec['q2'] = min_budget(2, r, n, e, M, eta, D)
    rec['q4'] = min_budget(4, r, n, e, M, eta, D) if r == 3 else None
    return rec
if __name__ == '__main__':
    out = {}
    # (a) r = 2 grid, two endings, with the corrected range of g and a2 < kappa
    E = [F(1, 100), F(1, 20), F(1, 10)]; LAM = [F(0), F(1, 10)]; rows = []
    for e in E:
        for lam in LAM:
            for M in (1, 16):
                for eta in (F(1, 100), F(1, 1000)):
                    for D in range(8, 65):
                        n = D + 2; rec = dict(e=float(e), lam=float(lam), M=M, eta=float(eta), D=D)
                        rec['floor'] = next((a for a in range(D) if e2.floor(n, a, e, lam, M) <= eta), None)
                        for q in (2, 4, 8, 256):
                            rec['q%d' % q] = next((a for a in range(D) if e2.best(n, a, q, e, lam, M) <= eta), None)
                        rows.append(rec)
    with open('data/x2a.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('a: points', len(rows), 'infeasible', sum(r['q2'] is None for r in rows),
          'q2>q256', sum(r['q2'] > r['q256'] for r in rows), 'q4', sum(r['q4'] > r['q256'] for r in rows), 'q8', sum(r['q8'] > r['q256'] for r in rows),
          'max', max(r['q2'] - r['q256'] for r in rows), 'floor==q256', all(r['floor'] == r['q256'] for r in rows))
    # (b) r in {3, 4}
    args = [(r, D, e, M, eta) for r in (3, 4) for D in range(8, 65, 4) for e in (0.01, 0.05, 0.10) for M in (1, 16) for eta in (1e-2, 1e-3)]
    with Pool(9) as pl: B = pl.map(part_b, args, chunksize=2)
    json.dump(B, open('data/x2b.json', 'w'))
    for r in (3, 4):
        S = [x for x in B if x['r'] == r]; d2 = [x['q2'] - x['lim'] for x in S if x['q2'] is not None and x['lim'] is not None]
        print('b: r', r, 'points', len(S), 'q2-lim dist', {v: d2.count(v) for v in sorted(set(d2))}, 'infeasible', sum(x['q2'] is None for x in S))
        if r == 3:
            d4 = [x['q4'] - x['lim'] for x in S if x['q4'] is not None]; print('   q4-lim dist', {v: d4.count(v) for v in sorted(set(d4))})
    # (c) fixed common length and (e) cost
    D, M, e, eta, k, L = 24, 16, 0.05, 1e-2, 120, 8000; C = []
    for n in (25, 26, 27, 28):
        r = n - D
        a2b = min_budget(2, r, n, e, M, eta, D); a2l = min_budget(0, r, n, e, M, eta, D)
        mb = design(2, r, n, a2b)
        eb = expected_dim(2, r, mb, e)
        el = sum(math.comb(n, j) * e ** j * (1 - e) ** (n - j) * max(0, j - r) for j in range(n + 1))
        bits2 = n * (L + k); bits256 = n * (L + 8 * k)
        ratio = (M * (eb - el) * (L + math.ceil(math.log2(k)))) / (7 * k * r)   # eq. (breakeven): parity packets only, private header log2 k
        C.append(dict(n=n, r=r, a2_bin=a2b, a2_lim=a2l, Edim_bin=eb, Edim_lim=el, priv_bin=M * eb, priv_lim=M * el,
                      common_bits_bin=bits2, common_bits_256=bits256, breakeven=ratio,
                      risk_bin=group(fail_prob(2, r, mb, a2b, e), M), risk_lim=group(tail(n, r + a2l, e), M)))
        print('c:', {k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in C[-1].items()})
    json.dump(C, open('data/x2c.json', 'w'))

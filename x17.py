"""X17: r = 2 outer code chosen by (group risk, expected private traffic). For every size g0 of the direction
of the last column, the other q directions are balanced; the pair (group risk bound, ending averaged expected
remainder) is minimised lexicographically. Checks the closed forms of the expected remainder against all
erasure patterns, shows a tie in risk with unequal traffic, and compares with the rule of least risk alone
on the grid of X2(a). Writes data/x17.json. No sampling."""
import csv, itertools, json
from fractions import Fraction as F
import e2
remainders = e2.remainders
def brute(n, q, e, g0):
    g = [g0] + e2.balanced(n - g0, q); col = [j for j, x in enumerate(g) for _ in range(x)]      # last position has direction 0
    col = col[g0:] + col[:g0]; early = late = F(0)
    for E in itertools.product((0, 1), repeat=n):
        lost = [c for c, b in zip(col, E) if b]; rk = 0 if not lost else (1 if len(set(lost)) == 1 else 2)
        p = e ** len(lost) * (1 - e) ** (n - len(lost)); late += p * (len(lost) - rk)
        if E[-1]: early += p / e * (len(lost) - rk)
    return early, late
def choose(n, a2, q, e, lam, M):
    g0 = e2.select(n, a2, q, e, lam, M); ee, el = remainders(n, q, e, g0)
    return (e2.group(*e2.single(n, a2, q, e, g0), lam, M), lam * ee + (1 - lam) * el), g0
if __name__ == '__main__':
    e = F(1, 10)
    for n, q, g0 in ((5, 2, 1), (5, 2, 2), (6, 2, 3), (6, 4, 2), (7, 2, 1)): assert remainders(n, q, e, g0) == brute(n, q, e, g0), (n, q, g0)
    out = dict(formula_checked=True)
    # a tie in risk with unequal traffic: n = 6, q = 2, a2 = 2, counting limit attained for g0 = 1, 2, 3
    lam = F(1, 5); tie = []
    for g0 in (1, 2, 3):
        pe, pl = e2.single(6, 2, 2, e, g0); ee, el = remainders(6, 2, e, g0)
        tie.append(dict(g0=g0, risk=e2.group(pe, pl, lam, 16), traffic=lam * ee + (1 - lam) * el))
    assert len({x['risk'] for x in tie}) == 1 and len({x['traffic'] for x in tie}) == 3
    tie = [dict(g0=x['g0'], risk=float(x['risk']), traffic=float(x['traffic'])) for x in tie]
    out['tie'] = tie; out['tie_choice'] = choose(6, 2, 2, e, lam, 16)[1]; print(tie, out['tie_choice'])
    # the grid of X2(a): does the second criterion change the smallest a2 or the risk? (it cannot) how often the code?
    diff = 0; pts = 0
    for row in csv.DictReader(open('data/x2a.csv')):
        e_, lam_, M_, eta, D = F(row['e']), F(row['lam']), int(row['M']), float(row['eta']), int(row['D'])
        for q in (2, 4, 8):
            a2 = int(row['q%d' % q]); n = D + 2; key, g0 = choose(n, a2, q, e_, lam_, M_)
            assert float(key[0]) <= eta and abs(float(key[0]) - float(e2.best(n, a2, q, e_, lam_, M_))) < 1e-15
            first = min(range(1, n), key=lambda g: e2.group(*e2.single(n, a2, q, e_, g), lam_, M_)); pts += 1; diff += first != g0
    out['grid_points'] = pts; out['grid_changed'] = diff; print('grid', pts, 'code changed', diff)
    # regression at lambda = 0: the smallest risk minimiser g0 = 1 is not the choice
    assert e2.select(6, 2, 2, e, F(0), 16) == 2 and min(range(1, 6), key=lambda g: e2.group(*e2.single(6, 2, 2, e, g), F(0), 16)) == 1
    # the cells simulated in X3 and the equal length table: does the shared selector change the code?
    import x3
    cells = [(M_, e_, lam_) for M_ in (16, 64) for e_ in (0.05, 0.10) for lam_ in (0.0, 0.1)]
    old = [min(range(1, 26), key=lambda g: e2.group(*e2.single(26, 2, 2, e_, g), lam_, M_)) for M_, e_, lam_ in cells]
    new = [e2.select(26, 2, 2, e_, lam_, M_) for M_, e_, lam_ in cells]
    out['x3_cells'] = dict(old=old, new=new, same_multiset=[sorted([o] + e2.balanced(26 - o, 2)) == sorted([n_] + e2.balanced(26 - n_, 2)) for o, n_ in zip(old, new)], same=[o == n_ for o, n_ in zip(old, new)])
    print('x3 cells', out['x3_cells'])
    json.dump(out, open('data/x17.json', 'w'), indent=1)

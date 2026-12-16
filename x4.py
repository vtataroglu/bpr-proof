"""X4: exhaustive comparison of joint and split designs on small binary instances."""
import itertools, json, random
import numpy as np
K, D, A, E = 4, 2, 1, 0.1
def span(vs):
    S = {0}
    for v in vs: S |= {s ^ v for s in S}
    return frozenset(S)
SUB = sorted({span(c) for r in range(0, 5) for c in itertools.combinations(range(1, 16), r)}, key=lambda s: (len(s), sorted(s)))
ID = {s: i for i, s in enumerate(SUB)}
DIM = np.array([len(s).bit_length() - 1 for s in SUB])
JOIN = np.array([[ID[span(list(s) + [v])] for v in range(16)] for s in SUB])
PLANES = [i for i, s in enumerate(SUB) if len(s) == 4]
def risks(family, n):
    """Group risk of every code (c1..cn), index = sum c_t 16^t, for row spaces `family` (subspace ids)."""
    N = 16 ** n; idx = np.arange(N); rows = [(idx >> (4 * t)) & 15 for t in range(n)]
    surv = np.ones(N)
    for r0 in family:
        p = np.zeros(N)
        for S in range(1 << n):                      # S = received set
            sid = np.full(N, r0)
            for t in range(n):
                if S >> t & 1: sid = JOIN[sid, rows[t]]
            bad = (4 - DIM[sid]) > A
            got = bin(S).count('1')
            p += bad * (1 - E) ** got * E ** (n - got)
        surv *= 1 - p
    return 1 - surv
def split_codes(family, n):
    """Indices of codes of the form G L with an a1-completer L (kappa = D - a1 rows) and full-rank G."""
    out = set()
    for a1 in (0, 1):
        kap = D - a1
        if n < kap: continue
        for L in itertools.product(range(16), repeat=kap):
            sidL = 0
            if any((4 - DIM[ID[span(list(SUB[r0]) + list(L))]]) > a1 for r0 in family): continue
            for G in itertools.product(range(1, 1 << kap), repeat=n):       # nonzero rows of G as masks over L
                rk = len(span(list(G))).bit_length() - 1
                if rk < kap: continue
                code = [0] * n
                for t, g in enumerate(G):
                    for b in range(kap):
                        if g >> b & 1: code[t] ^= L[b]
                out.add(sum(c << (4 * t) for t, c in enumerate(code)))
    return np.array(sorted(out))
if __name__ == '__main__':
    rnd = random.Random(274); res = []
    for M in (3, 4):
        for f in range(200):
            fam = rnd.sample(PLANES, M)
            for n in (2, 3, 4):
                R = risks(fam, n); sc = split_codes(fam, n)
                rj = float(R.min()); rs = float(R[sc].min()) if len(sc) else None
                res.append(dict(M=M, f=f, n=n, joint=rj, split=rs))
    json.dump(res, open('data/x4.json', 'w'))
    for M in (3, 4):
        for n in (2, 3, 4):
            S = [r for r in res if r['M'] == M and r['n'] == n]
            have = [r for r in S if r['split'] is not None]
            eq = sum(1 for r in have if r['split'] <= r['joint'] * (1 + 1e-9))
            ratio = [r['split'] / r['joint'] for r in have if r['joint'] > 0]
            print('M', M, 'n', n, 'families', len(S), 'split exists', len(have), 'equal', eq, 'max ratio %.3f' % (max(ratio) if ratio else 1), 'mean ratio %.3f' % (sum(ratio) / len(ratio) if ratio else 1),
                  'mean joint %.4f' % (sum(r['joint'] for r in S) / len(S)))

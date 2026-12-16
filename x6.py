"""X6: Boundary comparisons, split codes and receivers with unequal deficits."""
import itertools, json, math, random, sys
import numpy as np
from multiprocessing import Pool
import x1, x5, e2
from rep import design, design_fh
def boundary(arg):
    M, t = arg
    nulls = x5.instance('eq', 24, M, t)
    rows, _ = design(nulls, 120, 0, random.Random(t)); fh = design_fh(nulls, 120, 0)
    return dict(M=M, t=t, rep=len(rows), fh=len(fh))
def fh_x1(arg):
    ens, M, t = arg
    nulls, k, D, j = x1.instance(ens, M, t); fh = design_fh(nulls, k, 0)
    return dict(ens=ens, M=M, t=t, D=D, fh=None if fh is None else len(fh))
# ---- split versus joint on point row spaces, k = 4, D = 3, a = 1 ----
K, D, A, E = 4, 3, 1, 0.1
def span(vs):
    S = {0}
    for v in vs: S |= {s ^ v for s in S}
    return frozenset(S)
SUB = sorted({span(c) for r in range(0, 5) for c in itertools.combinations(range(1, 16), r)}, key=lambda s: (len(s), sorted(s)))
ID = {s: i for i, s in enumerate(SUB)}
DIM = np.array([len(s).bit_length() - 1 for s in SUB])
JOIN = np.array([[ID[span(list(s) + [v])] for v in range(16)] for s in SUB])
def split_job(arg):
    M, f, n = arg
    rnd = random.Random(1000 * M + f); fam = [ID[span([p])] for p in rnd.sample(range(1, 16), M)]
    N = 16 ** n; idx = np.arange(N); rows = [(idx >> (4 * t)) & 15 for t in range(n)]
    surv = np.ones(N); full_def = np.zeros(N, dtype=int)
    for r0 in fam:
        p = np.zeros(N)
        for S in range(1 << n):
            sid = np.full(N, r0)
            for t in range(n):
                if S >> t & 1: sid = JOIN[sid, rows[t]]
            got = bin(S).count('1'); p += ((4 - DIM[sid]) > A) * (1 - E) ** got * E ** (n - got)
            if S == (1 << n) - 1: full_def = np.maximum(full_def, 4 - DIM[sid])
        surv *= 1 - p
    risk = 1 - surv
    sid = np.zeros(N, dtype=int)
    for t in range(n): sid = JOIN[sid, rows[t]]
    dim = DIM[sid]
    split = ((dim == D) & (full_def <= 0)) | ((dim == D - 1) & (full_def <= 1))
    return dict(M=M, f=f, n=n, joint=float(risk.min()), split=float(risk[split].min()) if split.any() else None,
                joint_dim=int(dim[int(risk.argmin())]))
# ---- group risk with unequal deficits ----
def hetero(t):
    import x3
    Mh = 16; nulls = x5.instance('nat', 0, Mh, t); k = 120; d = [len(n) for n in nulls]; Dm = max(d)
    L, _ = design(nulls, k, 0, random.Random(t)); assert len(L) == Dm
    n = Dm + 2; e = 0.05; cols, g = x3.columns(2, n, 0.0, e, Mh); P = x3.parity_rows(cols, 2)
    code = list(L)
    for j_ in range(2):
        v = 0
        for i in range(Dm):
            if P[j_][i]: v ^= L[i]
        code.append(v)
    img = [[sum(x3.par(w & v) << s for s, v in enumerate(nl)) for w in code] for nl in nulls]
    g_ = x1.rng('R27', 'X6', 'hetero', t); fails = 0; trials = 20000
    for _ in range(trials):
        lost = g_.random((Mh, n)) < e; bad = False
        for i in np.nonzero(lost.sum(axis=1) > 2)[0]:
            if d[i] - x3.rank([img[i][s] for s in range(n) if not lost[i, s]]) > 2: bad = True; break
        fails += bad
    pe, pl = e2.single(n, 2, 2, e, g); ub = 1 - (1 - pl) ** Mh
    lbp = 1.0
    for di in d:
        b = pl if di == Dm else sum(math.comb(n, r) * (1 - e) ** r * e ** (n - r) for r in range(0, di - 2))
        lbp *= 1 - b
    return dict(t=t, D=Dm, top=sum(x == Dm for x in d), n=n, fails=fails, trials=trials, ub=ub, lb=1 - lbp)
if __name__ == '__main__':
    out = {}
    with Pool(9) as pl:
        out['boundary'] = pl.map(boundary, [(M, t) for M in (88, 96, 97, 98, 104, 112) for t in range(50)], chunksize=2)
        cells = [(e, M) for e in x1.MSET for M in x1.MSET[e] if M <= 64]
        out['fh_x1'] = pl.map(fh_x1, [(e, M, t) for e, M in cells for t in range(50)], chunksize=4)
        out['hetero'] = pl.map(hetero, range(10))
        out['split'] = pl.map(split_job, [(M, f, n) for M in (4, 5, 6) for f in range(100) for n in (3, 4, 5)], chunksize=2)
    json.dump(out, open('data/x6.json', 'w'))
    for M in (88, 96, 97, 98, 104, 112):
        S = [r for r in out['boundary'] if r['M'] == M]; print('boundary', M, 'REP', sum(r['rep'] == 24 for r in S), 'FH', sum(r['fh'] == 24 for r in S))
    for e, M in cells:
        S = [r for r in out['fh_x1'] if (r['ens'], r['M']) == (e, M)]; print('FH', e, M, sum(r['fh'] == r['D'] for r in S), 'of', len(S))
    for r in out['hetero']: print('hetero', r['D'], r['top'], 'est %.4f lb %.4f ub %.4f' % (r['fails'] / r['trials'], r['lb'], r['ub']))
    for M in (4, 5, 6):
        for n in (3, 4, 5):
            S = [r for r in out['split'] if r['M'] == M and r['n'] == n]; have = [r for r in S if r['split'] is not None]
            eq = sum(r['split'] <= r['joint'] * (1 + 1e-9) for r in have); ratio = [r['split'] / r['joint'] for r in have]
            print('split M', M, 'n', n, 'families', len(S), 'with split', len(have), 'equal', eq, 'max ratio %.3f' % max(ratio), 'mean %.3f' % (sum(ratio) / len(ratio)), 'joint dims', sorted(set(r['joint_dim'] for r in S)))

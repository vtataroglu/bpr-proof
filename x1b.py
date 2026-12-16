"""X1b: the deterministic rule up to the exact threshold on short files.
q = 2: conditional-expectation rule with the estimator f_j.  q = 3: first vector outside the forbidden union."""
import itertools, json, random, sys
from fractions import Fraction as F
from multiprocessing import Pool
def par(x): return bin(x).count('1') & 1
def reduce(b, v):
    while v:
        p = v.bit_length() - 1
        if p in b: v ^= b[p]
        else: return v
    return 0
def add(b, v):
    v = reduce(b, v)
    if v: b[v.bit_length() - 1] = v
def orth(vs, k):
    """Basis of the orthogonal complement of span(vs) in GF(2)^k."""
    b = {}
    for v in vs: add(b, v)
    for p in sorted(b):
        for p2 in b:
            if p2 != p and b[p2] >> p & 1: b[p2] ^= b[p]
    out = []
    for f in range(k):
        if f in b: continue
        v = 1 << f
        for p, row in b.items():
            if row >> f & 1: v |= 1 << p
        out.append(v)
    return out
def choose(constraints, weights, k):
    """Minimise sum_c weights[c] * 1[N_c w = 0] by fixing coordinates; constraints are lists of k-bit masks."""
    cols = [[sum(((v >> t) & 1) << s for s, v in enumerate(N)) for t in range(k)] for N in constraints]
    suf = []
    for c in cols:
        b = {}; lst = [None] * (k + 1); lst[k] = {}
        for t in range(k - 1, -1, -1):
            add(b, c[t]); lst[t] = dict(b)
        suf.append(lst)
    s = [0] * len(cols); w = 0
    def est(t, s_):
        return sum(F(weights[i], 2 ** len(suf[i][t])) for i in range(len(cols)) if reduce(suf[i][t], s_[i]) == 0)
    for t in range(k):
        s1 = [s[i] ^ cols[i][t] for i in range(len(cols))]
        if est(t + 1, s1) <= est(t + 1, s):
            s = s1; w |= 1 << t
    return w
def rule(points, k, steps):
    """Packets by the estimator f_j(w) = sum_i 1[w in <p_i> + W_j] - (M-1) 1[w in W_j]. True if no point ends in W."""
    W = []
    for j in range(steps):
        cons = [orth(W + [p], k) for p in points] + [orth(W, k)]
        w = choose(cons, [1] * len(points) + [-(len(points) - 1)], k)
        b = {}
        for x in W: add(b, x)
        if reduce(b, w) == 0: return False                 # w must leave W_j
        W.append(w)
    b = {}
    for x in W: add(b, x)
    return all(reduce(b, p) != 0 for p in points)
def chunk_job(arg):
    k, steps, fams = arg
    return sum(1 for f in fams if rule(list(f), k, steps)), len(fams)
def run_all(k, D, a, M, pool):
    pts = list(range(1, 1 << k)); fams = list(itertools.combinations(pts, M))
    chunks = [(k, D - a, fams[i:i + 2000]) for i in range(0, len(fams), 2000)]
    res = pool.map(chunk_job, chunks)
    return sum(r[0] for r in res), sum(r[1] for r in res)
# ---- q = 3, vectors as tuples ----
def span3(vs, k):
    S = {tuple([0] * k)}
    for v in vs:
        S |= {tuple((x + c * y) % 3 for x, y in zip(s, v)) for s in S for c in (1, 2)}
    return S
def greedy3(points, k, steps):
    allv = list(itertools.product(range(3), repeat=k)); W = []
    for j in range(steps):
        SW = span3(W, k); forb = set(SW)
        for p in points: forb |= span3(W + [p], k)
        w = next((v for v in allv if v not in forb), None)
        if w is None: return False
        W.append(w)
    SW = span3(W, k)
    return all(p not in SW for p in points)
if __name__ == '__main__':
    out = []
    with Pool(9) as pool:
        for k, D, a, M in ((4, 3, 1, 6), (5, 4, 1, 6)):
            ok, n = run_all(k, D, a, M, pool); out.append(dict(q=2, k=k, D=D, a=a, M=M, families=n, ok=ok, kind='all')); print(out[-1], flush=True)
        k, D, a = 6, 5, 2; rnd = random.Random(27)
        block = list(range(1, 16))                          # points of a 4-dimensional subspace: 15 = Theta
        assert not rule(block, k, D - a)
        sub = [tuple(block[:i] + block[i + 1:]) for i in range(15)]
        ok = sum(chunk_job((k, D - a, sub[i:i + 2]))[0] for i in range(0, 15, 2))
        out.append(dict(q=2, k=k, D=D, a=a, M=14, families=15, ok=ok, kind='threshold family minus one')); print(out[-1], flush=True)
        fams = [tuple(rnd.sample(range(1, 64), 14)) for _ in range(2000)]
        res = pool.map(chunk_job, [(k, D - a, fams[i:i + 50]) for i in range(0, 2000, 50)])
        out.append(dict(q=2, k=k, D=D, a=a, M=14, families=2000, ok=sum(r[0] for r in res), kind='random')); print(out[-1], flush=True)
    k, D, a = 5, 4, 1
    pts3 = [v for v in itertools.product(range(3), repeat=k) if any(v) and next(x for x in v if x) == 1]
    block = [v for v in pts3 if v[3] == 0 and v[4] == 0]    # 13 points of a 3-dimensional subspace
    assert len(block) == 13 and not greedy3(block, k, D - a)
    ok = sum(greedy3(block[:i] + block[i + 1:], k, D - a) for i in range(13))
    out.append(dict(q=3, k=k, D=D, a=a, M=12, families=13, ok=ok, kind='threshold family minus one')); print(out[-1], flush=True)
    rnd = random.Random(3); ok = sum(greedy3(rnd.sample(pts3, 12), k, D - a) for _ in range(2000))
    out.append(dict(q=3, k=k, D=D, a=a, M=12, families=2000, ok=ok, kind='random')); print(out[-1], flush=True)
    json.dump(out, open('data/x1b.json', 'w'), indent=1)

"""E1: common packets needed before every receiver is within its private budget."""
import hashlib, json, sys
import numpy as np
from multiprocessing import Pool

K, NPOOL, NROWS, DEQ, CAP = 120, 240, 96, 24, 16
DEG = [1, 2, 4, 10, 40]
PR = [0.0113, 0.5487, 0.2770, 0.1052, 0.0578]
BUDGETS = [0, 1, 2, 3, 4]
MS = [2, 4, 8, 16, 32, 64]
POPS = ['NAT', 'EQ']
TRIALS = 100

def rng(*a):
    h = hashlib.sha256('|'.join(map(str, a)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], 'big'))

def insert(basis, v):
    while v:
        p = v.bit_length() - 1
        if p in basis: v ^= basis[p]
        else:
            basis[p] = v; return True
    return False

def nullspace(basis):
    b = dict(basis)
    for p in sorted(b):
        for p2 in b:
            if p2 != p and b[p2] >> p & 1: b[p2] ^= b[p]
    out = []
    for f in range(K):
        if f in b: continue
        v = 1 << f
        for p, row in b.items():
            if row >> f & 1: v |= 1 << p
        out.append(v)
    return out

def bits(v): return [(v >> i) & 1 for i in range(K)]

def instance(pop, M, t):
    """Returns pool rows, chosen row indices per receiver, null bases (ints) and regeneration counter."""
    j = 0
    while True:
        g = rng('R26', 'E1', pop, M, t, j)
        pool = []
        for _ in range(NPOOL):
            d = int(g.choice(DEG, p=PR))
            v = 0
            for s in g.choice(K, size=d, replace=False): v |= 1 << int(s)
            pool.append(v)
        picks, nulls, ok = [], [], True
        for _ in range(M):
            order = g.permutation(NPOOL)
            basis, used = {}, []
            if pop == 'NAT':
                used = [int(x) for x in order[:NROWS]]
                for x in used: insert(basis, pool[x])
            else:
                for x in order:
                    used.append(int(x)); insert(basis, pool[int(x)])
                    if len(basis) == K - DEQ: break
                if len(basis) != K - DEQ: ok = False; break
            picks.append(used); nulls.append(nullspace(basis))
        if ok: return pool, picks, nulls, j
        j += 1

def tables(s):
    q = 1 << s
    if s == 1:
        mul = np.array([[0, 0], [0, 1]], np.uint8); inv = np.array([0, 1], np.uint8); return q, mul, inv
    poly = {2: 0x7, 8: 0x11D}[s]
    exp = [1] * (2 * q); x = 1
    for i in range(q - 1):
        exp[i] = x; x <<= 1
        if x & q: x ^= poly
    for i in range(q - 1, 2 * q): exp[i] = exp[i - (q - 1)]
    log = [0] * q
    for i in range(q - 1): log[exp[i]] = i
    mul = np.zeros((q, q), np.uint8)
    for a in range(1, q):
        for b in range(1, q): mul[a, b] = exp[log[a] + log[b]]
    inv = np.zeros(q, np.uint8)
    for a in range(1, q): inv[a] = exp[(q - 1 - log[a]) % (q - 1)]
    return q, mul, inv

def random_field(nulls, s, g):
    q, mul, inv = tables(s)
    N = [np.array([bits(v) for v in n], np.uint8).reshape(len(n), K) for n in nulls]
    D = max(len(n) for n in nulls)
    out = [None] * len(BUDGETS)
    for c in range(0, D + CAP + 1):
        mx = max(x.shape[0] for x in N)
        for a in BUDGETS:
            if out[a] is None and mx <= a: out[a] = c
        if mx == 0 or c == D + CAP: break
        w = g.integers(0, q, K).astype(np.uint8)
        for i, A in enumerate(N):
            if A.shape[0] == 0: continue
            sv = np.bitwise_xor.reduce(mul[A, w[None, :]], axis=1)
            nz = np.nonzero(sv)[0]
            if nz.size == 0: continue
            p = nz[0]; f = mul[sv, inv[sv[p]]]
            rows = nz[1:]
            if rows.size: A[rows] ^= mul[f[rows][:, None], A[p][None, :]]
            N[i] = np.delete(A, p, axis=0)
    return out

def search_binary(nulls, a, g, keep=False):
    N = [np.array([bits(v) for v in n], np.uint8).reshape(len(n), K) for n in nulls]
    D = max(len(n) for n in nulls)
    rows = []
    for c in range(0, D + CAP + 1):
        act = [i for i, A in enumerate(N) if A.shape[0] > a]
        if not act: return (c, rows) if keep else c
        if c == D + CAP: break
        S = np.vstack([N[i] for i in act]).astype(np.float64)
        off = np.cumsum([0] + [N[i].shape[0] for i in act])[:-1]
        best, bestn = None, -1
        for _ in range(16):
            cand = g.integers(0, 2, (256, K)).astype(np.uint8)
            with np.errstate(all='ignore'):
                P = (cand.astype(np.float64) @ S.T) % 2
            cnt = (np.maximum.reduceat(P, off, axis=1) > 0).sum(axis=1)
            m = int(cnt.argmax())
            if cnt[m] > bestn: bestn, best = int(cnt[m]), cand[m].copy()
            if bestn == len(act): break
        w = best; rows.append(w)
        for i in act:
            A = N[i]; sv = (A @ w) & 1
            nz = np.nonzero(sv)[0]
            if nz.size == 0: continue
            p = nz[0]
            if nz.size > 1: A[nz[1:]] ^= A[p]
            N[i] = np.delete(A, p, axis=0)
    return (None, rows) if keep else None

def job(arg):
    pop, M, t = arg
    pool, picks, nulls, j = instance(pop, M, t)
    d = [len(n) for n in nulls]
    basis = {}
    for n in nulls:
        for v in n: insert(basis, v)
    h = hashlib.sha256(json.dumps([pool, picks]).encode()).hexdigest()[:20]
    rec = dict(pop=pop, M=M, t=t, j=j, id=h, d=d, D=max(d), sumd=sum(d), span=len(basis), direct=len(basis) == sum(d))
    for s in (1, 2, 8):
        rec['R%d' % (1 << s)] = random_field(nulls, s, rng('R26', 'E1', pop, M, t, 'R', s))
    rec['S2'] = [search_binary(nulls, a, rng('R26', 'E1', pop, M, t, 'S2', a)) for a in BUDGETS]
    return rec

if __name__ == '__main__':
    args = [(p, M, t) for p in POPS for M in MS for t in range(TRIALS)]
    if len(sys.argv) > 1 and sys.argv[1] == 'smoke':
        import time
        for a in (('NAT', 2, 0), ('EQ', 16, 0), ('NAT', 64, 0)):
            t0 = time.time(); print(job(a), round(time.time() - t0, 2))
        sys.exit()
    with Pool(9) as pl, open('data/e1.jsonl', 'w') as f:
        for rec in pl.imap(job, args, chunksize=4):
            f.write(json.dumps(rec) + '\n'); f.flush()

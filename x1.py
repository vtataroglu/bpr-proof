"""X1: lossless common phase on fresh ensembles."""
import hashlib, json, math, sys, time
import numpy as np
from multiprocessing import Pool
from rep import design
BUD = [0, 1, 2, 3, 4]
ENS = {'L1': ('gi', 120), 'L2': ('rs', 120), 'L3': ('un', 120), 'L4': ('gi', 60), 'L5': ('gi', 240)}
MSET = {'L1': [16, 64, 128, 256, 512], 'L3': [16, 64, 128, 256, 512], 'L2': [16, 64, 256], 'L4': [16, 64, 256], 'L5': [16, 64, 256]}
TR = 50
def rng(*a):
    return np.random.default_rng(int.from_bytes(hashlib.sha256('|'.join(map(str, a)).encode()).digest()[:8], 'big'))
def insert(b, v):
    while v:
        p = v.bit_length() - 1
        if p in b: v ^= b[p]
        else:
            b[p] = v; return True
    return False
def nullspace(basis, k):
    b = dict(basis)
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
def degree_law(kind, k):
    # E. Haytaoglu, IEEE Trans. Commun. 74, 2378-2390 (2026), doi:10.1109/TCOMM.2025.3644448.
    if kind == 'gi':
        return [1, 2, 4, 10, 40], [0.0113, 0.5487, 0.2770, 0.1052, 0.0578]
    c, delta = 0.1, 0.5                                   # robust soliton
    R = c * math.log(k / delta) * math.sqrt(k); piv = int(round(k / R))
    rho = [0.0] + [1.0 / k] + [1.0 / (d * (d - 1)) for d in range(2, k + 1)]
    tau = [0.0] * (k + 1)
    for d in range(1, piv): tau[d] = R / (d * k)
    if 1 <= piv <= k: tau[piv] = R * math.log(R / delta) / k
    w = [rho[d] + tau[d] for d in range(1, k + 1)]; z = sum(w)
    return list(range(1, k + 1)), [x / z for x in w]
def instance(ens, M, t):
    kind, k = ENS[ens]; D = k // 5; j = 0
    while True:
        g = rng('R27', 'X1', ens, M, t, j); nulls = []; ok = True
        if kind == 'un':
            for _ in range(M):
                while True:
                    basis = {}
                    for _ in range(k - D):
                        insert(basis, int.from_bytes(g.bytes((k + 7) // 8), 'big') & ((1 << k) - 1))
                    if len(basis) == k - D: break
                nulls.append(nullspace(basis, k))
        else:
            degs, pr = degree_law(kind, k); pool = []
            for _ in range(2 * k):
                d = int(g.choice(degs, p=pr)); v = 0
                for s in g.choice(k, size=d, replace=False): v |= 1 << int(s)
                pool.append(v)
            for _ in range(M):
                basis = {}
                for x in g.permutation(2 * k):
                    insert(basis, pool[int(x)])
                    if len(basis) == k - D: break
                if len(basis) != k - D: ok = False; break
                nulls.append(nullspace(basis, k))
        if ok: return nulls, k, D, j
        j += 1
def tables(s):
    q = 1 << s
    if s == 1: return q, np.array([[0, 0], [0, 1]], np.uint8), np.array([0, 1], np.uint8)
    poly = {2: 0x7, 8: 0x11D}[s]; exp = [1] * (2 * q); x = 1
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
def random_field(nulls, k, s, g, cap=24):
    q, mul, inv = tables(s)
    N = [np.array([[(v >> i) & 1 for i in range(k)] for v in n], np.uint8).reshape(len(n), k) for n in nulls]
    D = max(len(n) for n in nulls); out = [None] * len(BUD)
    for c in range(0, D + cap + 1):
        mx = max(x.shape[0] for x in N)
        for a in BUD:
            if out[a] is None and mx <= a: out[a] = c
        if mx == 0 or c == D + cap: break
        w = g.integers(0, q, k).astype(np.uint8)
        for i, A in enumerate(N):
            if A.shape[0] == 0: continue
            sv = np.bitwise_xor.reduce(mul[A, w[None, :]], axis=1); nz = np.nonzero(sv)[0]
            if nz.size == 0: continue
            p = nz[0]; f = mul[sv, inv[sv[p]]]; rows = nz[1:]
            if rows.size: A[rows] ^= mul[f[rows][:, None], A[p][None, :]]
            N[i] = np.delete(A, p, axis=0)
    return out
def job(arg):
    import random
    ens, M, t = arg
    nulls, k, D, j = instance(ens, M, t)
    rec = dict(ens=ens, M=M, t=t, k=k, D=D, j=j, REP=[], sec=[])
    for a in BUD:
        t0 = time.process_time(); rows, missed = design(nulls, k, a, random.Random(1000 * t + a))
        rec['REP'].append(None if rows is None else len(rows)); rec['sec'].append(round(time.process_time() - t0, 3))
    if M <= 64:
        rec['R2'] = random_field(nulls, k, 1, rng('R27', 'X1', ens, M, t, 'R', 1))
        rec['R256'] = random_field(nulls, k, 8, rng('R27', 'X1', ens, M, t, 'R', 8))
    return rec
if __name__ == '__main__':
    args = [(e, M, t) for e in ENS for M in MSET[e] for t in range(TR)]
    args.sort(key=lambda a: -a[1] * ENS[a[0]][1])
    with Pool(9) as pl, open('data/x1.jsonl', 'w') as f:
        for rec in pl.imap_unordered(job, args, chunksize=1):
            f.write(json.dumps(rec) + '\n'); f.flush()

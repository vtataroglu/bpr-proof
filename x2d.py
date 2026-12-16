"""X2(d): choice of a1 in the guaranteed split design with r = 2. Floating point evaluation."""
import json
from multiprocessing import Pool
import e2
def a1_min(q, M):
    a = 0
    while q ** (a + 1) < M: a += 1
    return a
def job(arg):
    Mq, e, lam, eta, D = arg; out = []
    for q in (2, 4, 8, 256):
        a0 = a1_min(q, Mq); tot = []
        for a1 in range(a0, a0 + 4):
            kap = D - a1; n = kap + 2
            a2 = next((a for a in range(kap) if e2.best(n, a, q, e, lam, Mq) <= eta), None) if kap >= 1 else None
            tot.append(None if a2 is None or a1 + a2 >= D else a1 + a2)
        out.append(dict(M=Mq, e=e, lam=lam, eta=eta, D=D, q=q, a1min=a0, tot=tot))
    return out
if __name__ == '__main__':
    args = [(Mq, e, lam, eta, D) for Mq in (16, 64) for e in (0.01, 0.05, 0.10) for lam in (0.0, 0.1) for eta in (1e-2, 1e-3) for D in range(8, 65)]
    with Pool(9) as pl: res = [x for chunk in pl.map(job, args, chunksize=8) for x in chunk]
    json.dump(res, open('data/x2d.json', 'w'))
    print(len(res))

"""X11: a design that tests the condition of Proposition 1 exactly, on the boundary instances of X6 (a = 0).
For every packet an independent transversal of the current null space bases is sought by matroid intersection
(linear matroid over F_2 on the labelled basis vectors, partition matroid with one vector per active receiver).
MI: the packet is the solution of w v_i = 1 for that transversal; the design stops when none exists.
MI+REP: when none exists, the two passes of REP are used for that packet. Writes data/x11.json."""
import json, random
from multiprocessing import Pool
import x5
from rep import solve, rand_vec, packet, par
from x10 import apply
def transversal(N, act):
    """Largest set of linearly independent vectors with at most one from each basis N[i], i in act.
    Returns {receiver: vector}. Augmenting paths in the exchange graph of the two matroids."""
    E = [(i, v) for i in act for v in N[i]]; I = {}                      # receiver -> index into E
    while True:
        chosen = list(I.values())                                        # indices of the current set
        piv = {}                                                         # echelon basis of the current set with combinations
        for pos, e in enumerate(chosen):
            v = E[e][1]; c = 1 << pos
            while v:
                p = v.bit_length() - 1
                if p in piv: v ^= piv[p][0]; c ^= piv[p][1]
                else: piv[p] = (v, c); break
        inset = set(chosen); comb = {}; src = []
        for e, (i, v) in enumerate(E):
            if e in inset: continue
            c = 0
            while v:
                p = v.bit_length() - 1
                if p in piv: v ^= piv[p][0]; c ^= piv[p][1]
                else: break
            if v: src.append(e)                                          # outside the span: the set stays independent
            else: comb[e] = c                                            # in the span: its circuit within the set
        users = {}                                                       # position in chosen -> outside elements whose circuit holds it
        for e, c in comb.items():
            pos = 0
            while c:
                if c & 1: users.setdefault(pos, []).append(e)
                c >>= 1; pos += 1
        posof = {e: pos for pos, e in enumerate(chosen)}
        prev = {e: None for e in src}; queue = list(src); end = None
        while queue and end is None:
            nxt = []
            for x in queue:
                i = E[x][0]
                if i not in I: end = x; break                            # receiver without a vector: path found
                y = I[i]
                if y in prev: continue
                prev[y] = x
                for x2 in users.get(posof[y], []):
                    if x2 not in prev: prev[x2] = y; nxt.append(x2)
            queue = nxt
        if end is None: return {i: E[e][1] for i, e in I.items()}
        x = end                                                          # augment along the path
        while x is not None:
            y = prev[x]; I[E[x][0]] = x
            if y is None: break
            x = prev[y]
            if E[x][0] != E[y][0] and I.get(E[y][0]) == y: del I[E[y][0]]
def rank(vs):
    piv = {}
    for v in vs:
        while v:
            p = v.bit_length() - 1
            if p in piv: v ^= piv[p]
            else: piv[p] = v; break
    return len(piv)
def run(nulls, seed, fallback, K=120, D=24, tries=24):
    rnd = random.Random(seed); N = [list(n) for n in nulls]; steps = 0; mi_steps = 0
    while any(N) and steps < D:
        act = [i for i in range(len(N)) if N[i]]
        T = transversal(N, act)
        assert rank(list(T.values())) == len(T) and all(T[i] in N[i] for i in T)
        w = None
        if len(T) == len(act):
            w = solve([T[i] for i in act]); assert w is not None; mi_steps += 1
        elif fallback:
            if len(act) <= K:
                for t in range(tries):
                    w = solve([rand_vec(N[i], rnd) for i in act])
                    if w is not None: break
            if w is None:
                base = sorted(act, key=lambda i: (len(N[i]), i))
                for t in range(tries):
                    order = base if t == 0 else sorted(act, key=lambda i: (len(N[i]), rnd.random()))
                    M2 = [list(nb) for nb in N]
                    if t:
                        for i in act: rnd.shuffle(M2[i])
                    w2, uns = packet(M2, order)
                    if not uns: w = w2; break
        if w is None: break
        N = apply(N, w); steps += 1
    return (not any(N)), steps, mi_steps
def job(arg):
    M, t = arg; nulls = x5.instance('eq', 24, M, t)
    a = run(nulls, t, False); b = run(nulls, t, True)
    return dict(M=M, t=t, mi=a[0], mi_steps=a[1], mirep=b[0], mirep_mi_steps=b[2])
if __name__ == '__main__':
    # brute-force check of the transversal size on small random families
    import itertools
    rnd = random.Random(1)
    for _ in range(300):
        fam = [[rnd.randrange(1, 64) for _ in range(rnd.randint(1, 3))] for _ in range(rnd.randint(1, 6))]
        best = 0
        for S in itertools.product(*[[None] + f for f in fam]):
            vs = [v for v in S if v is not None]
            if rank(vs) == len(vs): best = max(best, len(vs))
        assert len(transversal(fam, range(len(fam)))) == best
    with Pool(9) as pl: R = pl.map(job, [(M, t) for M in (64, 88, 96, 97, 98, 104) for t in range(50)], chunksize=1)
    json.dump(R, open('data/x11.json', 'w'))
    for M in (64, 88, 96, 97, 98, 104):
        S = [r for r in R if r['M'] == M]
        print(M, 'MI', sum(r['mi'] for r in S), 'MI+REP', sum(r['mirep'] for r in S), 'mean MI steps before stop %.1f' % (sum(r['mi_steps'] for r in S) / 50))

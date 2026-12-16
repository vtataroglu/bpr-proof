"""Lazy-representative designer over GF(2).  For one packet it keeps a subspace U with a linear
functional phi on it (the values the packet w must take).  A receiver is served for free when its
null space already contains a vector of U with phi = 1; otherwise a vector outside U is added with
phi = 1.  A receiver whose null space lies in U with phi = 0 on it cannot be served by this packet.
Bit masks throughout; a basis vector of U carries its phi value."""
def par(x): return bin(x).count('1') & 1

def reduce(piv, v):
    """Reduce v against the echelon basis piv: returns (residual, phi of the removed part)."""
    val = 0
    while v:
        p = v.bit_length() - 1
        if p in piv:
            v ^= piv[p][0]; val ^= piv[p][1]
        else: break
        if not v: break
    # continue below the first missing pivot
    if v:
        r = v; out = 0
        while r:
            p = r.bit_length() - 1
            if p in piv:
                r ^= piv[p][0]; val ^= piv[p][1]
            else:
                out |= 1 << p; r ^= 1 << p
        return out, val
    return 0, val

def packet(null_bases, order):
    """One packet for the receivers in `order` (indices into null_bases). Returns (w, unserved list)."""
    piv = {}; unserved = []
    for i in order:
        red = [reduce(piv, v) for v in null_bases[i]]       # (residual, value) of each basis vector
        # Gaussian elimination on residuals to find combinations inside U
        loc = {}; free = False; outside = None
        for r, val in red:
            while r:
                p = r.bit_length() - 1
                if p in loc:
                    r ^= loc[p][0]; val ^= loc[p][1]
                else:
                    loc[p] = (r, val); break
            else:
                if val: free = True; break                  # a vector of U with phi = 1
        if free: continue
        if loc:
            p = max(loc); r, val = loc[p]                    # v = (U part with phi = val) + r, want phi(v) = 1
            r2, v2 = reduce(piv, r)                          # r is already reduced; keeps the invariant simple
            piv[r2.bit_length() - 1] = (r2, 1 ^ val ^ v2)
        else:
            unserved.append(i)
    w = 0
    for p in sorted(piv):                                    # solve <w, b> = value for the echelon basis
        v, val = piv[p]
        if par(v & w & ((1 << p) - 1)) ^ val: w |= 1 << p
    return w, unserved

def solve(vs):
    """w with <w, v> = 1 for every v in vs, or None."""
    piv = {}
    for v in vs:
        r = 1
        while v:
            p = v.bit_length() - 1
            if p in piv:
                v ^= piv[p][0]; r ^= piv[p][1]
            else:
                piv[p] = (v, r); break
        else:
            if r: return None
    w = 0
    for p in sorted(piv):
        v, val = piv[p]
        if par(v & w & ((1 << p) - 1)) ^ val: w |= 1 << p
    return w

def rand_vec(basis, rnd):
    while True:
        v = 0
        for b in basis:
            if rnd.random() < 0.5: v ^= b
        if v: return v

def design(nulls, k, a=0, rnd=None, tries=24, cap=None):
    """Returns (packets, missed). Packets are k-bit masks; stops when every deficit is at most a.
    Each packet: first independent representatives (one linear solve), then lazy representatives
    under random receiver orders; the attempt that leaves the fewest active receivers unserved wins."""
    import random
    rnd = rnd or random.Random(0)
    N = [list(n) for n in nulls]; D = max(len(n) for n in N); cap = cap or D + 16
    rows = []; missed = 0
    while True:
        act = [i for i in range(len(N)) if len(N[i]) > a]
        if not act: return rows, missed
        if len(rows) >= cap: return None, missed
        best, bestu = None, None
        if len(act) <= k:
            for t in range(tries):
                w = solve([N[i][0] if t == 0 else rand_vec(N[i], rnd) for i in act])
                if w is not None:
                    best, bestu = w, 0; break
        if best is None:
            base = sorted(act, key=lambda i: (len(N[i]), i))
            for t in range(tries):
                order = base if t == 0 else sorted(act, key=lambda i: (len(N[i]), rnd.random()))
                if t:
                    for i in act: rnd.shuffle(N[i])  # In place. The order persists through the null space update.
                w, uns = packet(N, order)
                if bestu is None or len(uns) < bestu: best, bestu = w, len(uns)
                if bestu == 0: break
        w = best; missed += bestu; rows.append(w)
        for i in range(len(N)):
            hit = [v for v in N[i] if par(v & w)]
            if hit:
                p = hit[0]; N[i] = [v ^ p if par(v & w) else v for v in N[i] if v != p]

def design_fh(nulls, k, a=0, cap=None):
    """Full hitting baseline after Sung et al.: the first basis vector of every active null space, one
    elimination, receivers whose equation is inconsistent are skipped for this packet."""
    N = [list(n) for n in nulls]; D = max(len(n) for n in N); cap = cap or D + 16; rows = []
    while True:
        act = [i for i in range(len(N)) if len(N[i]) > a]
        if not act: return rows
        if len(rows) >= cap: return None
        piv = {}
        for i in act:
            v = N[i][0]; r = 1
            while v:
                p = v.bit_length() - 1
                if p in piv:
                    v ^= piv[p][0]; r ^= piv[p][1]
                else:
                    piv[p] = (v, r); break
        w = 0
        for p in sorted(piv):
            v, val = piv[p]
            if par(v & w & ((1 << p) - 1)) ^ val: w |= 1 << p
        rows.append(w)
        for i in range(len(N)):
            hit = [v for v in N[i] if par(v & w)]
            if hit:
                p = hit[0]; N[i] = [v ^ p if par(v & w) else v for v in N[i] if v != p]

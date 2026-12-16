"""X21: the early ending for general r. For a nonzero last column c, losing E and the last position leaves
|E| + 1 - rank(H_E, c) = |E| - rank(H_E modulo c) dimensions. Checked for 200 random binary parity check
matrices with r in {3, 4} and every loss set. Writes data/x21.json."""
import itertools, json, random
def rank(vs):
    b = {}
    for v in vs:
        while v:
            p = v.bit_length() - 1
            if p in b: v ^= b[p]
            else: b[p] = v; break
    return len(b)
if __name__ == '__main__':
    rnd = random.Random(3); sets = 0
    for _ in range(200):
        r = rnd.choice((3, 4)); n = rnd.randint(r + 1, 8); cols = [rnd.randrange(1, 2 ** r) for _ in range(n)]; c = cols[-1]; hb = c.bit_length() - 1
        proj = [(v ^ c if v >> hb & 1 else v) for v in cols[:-1]]                  # the other columns modulo c
        for k in range(n):
            for E in itertools.combinations(range(n - 1), k):
                assert len(E) + 1 - rank([cols[i] for i in E] + [c]) == len(E) - rank([proj[i] for i in E]); sets += 1
    json.dump(dict(codes=200, loss_sets=sets, identity_holds=True), open('data/x21.json', 'w')); print(sets)

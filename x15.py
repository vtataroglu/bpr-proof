"""X15: the two lower bounds for the ten unequal deficit instances of X6 (M = 16, r = 2, a2 = 2, e = 0.05,
lambda = 0). Universal: receiver i fails under every code when it obtains fewer than d_i - a packets.
Code dependent: the exact failure probability of the chosen outer code for the receivers of largest deficit
(the value stored as 'lb' in X6) and the universal term for the others. Writes data/x15.json."""
import json, math
import x5
if __name__ == '__main__':
    e = 0.05; a = 2; out = []; X6 = json.load(open('data/x6.json'))['hetero']
    for rec in X6:
        d = [len(nb) for nb in x5.instance('nat', 0, 16, rec['t'])]; n = max(d) + 2; assert n == rec['n']
        surv = 1.0
        for di in d: surv *= 1 - sum(math.comb(n, g) * (1 - e) ** g * e ** (n - g) for g in range(0, di - a))
        out.append(dict(t=rec['t'], universal=1 - surv, code=rec['lb'], est=rec['fails'] / rec['trials'], ub=rec['ub'])); assert 1 - surv <= rec['lb'] + 1e-12
    json.dump(out, open('data/x15.json', 'w'), indent=1)
    print('universal %.3f to %.3f' % (min(x['universal'] for x in out), max(x['universal'] for x in out)), 'code %.3f to %.3f' % (min(x['code'] for x in out), max(x['code'] for x in out)))
    print(all(x['universal'] <= x['est'] for x in out), all(x['code'] <= x['est'] for x in out))

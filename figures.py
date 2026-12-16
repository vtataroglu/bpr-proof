"""Regenerate the two data figures with Matplotlib."""
import json, csv, math, os, statistics as st
os.makedirs("results",exist_ok=True)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
X1 = [json.loads(l) for l in open('data/x1.jsonl')]
X2A = list(csv.DictReader(open('data/x2a.csv'))); X2B = json.load(open('data/x2b.json')); X2C = json.load(open('data/x2c.json'))
def wilson(x, n, z=1.959964):
    p = x / n; den = 1 + z * z / n; mid = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - hw, mid + hw
def cell(ens, M, m, a):
    S = [r for r in X1 if r['ens'] == ens and r['M'] == M]; assert len(S) == 50
    x = [r[m][a] - (r['D'] - a) for r in S]; assert min(x) >= 0
    return sum(v == 0 for v in x), st.mean(x)
MSET = {'L1': [16, 64, 128, 256, 512], 'L2': [16, 64, 256], 'L3': [16, 64, 128, 256, 512], 'L4': [16, 64, 256], 'L5': [16, 64, 256]}
def lgauss(q, n, c):
    return sum(math.log(q ** (n - i) - 1) - math.log(q ** (c - i) - 1) for i in range(c))
def Mstar(q, k, D, a):
    """First moment limit: ln(4 q^(c(k-c))) / (-ln pi), pi = q^(c(k-D)) [D,c]_q / [k,c]_q, c = D - a."""
    c = D - a
    lpi = c * (k - D) * math.log(q) + lgauss(q, D, c) - lgauss(q, k, c)
    return (c * (k - c) * math.log(q) + math.log(4)) / (-lpi)
ach = []
for a in range(5):
    ok = [M for M in MSET['L1'] if cell('L1', M, 'REP', a)[0] == 50 and cell('L3', M, 'REP', a)[0] == 50]
    ach.append(max(ok))
# ---- figure: lossless ----
plt.rcParams.update({'font.size': 8, 'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'axes.spines.top': False, 'axes.spines.right': False})
col = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#000000']; mk = ['o', 's', '^', 'D', 'v']
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.5))
for a in range(5):
    y = []; lo = []; hi = []
    for M in MSET['L1']:
        z = cell('L1', M, 'REP', a)[0]; l, h = wilson(z, 50); y.append(z / 50); lo.append(max(0.0, z / 50 - l)); hi.append(max(0.0, h - z / 50))
    xs = [math.log2(M) + (a - 2) * 0.04 for M in MSET['L1']]
    ax[0].errorbar(xs, y, yerr=[lo, hi], color=col[a], marker=mk[a], ms=4, lw=1.1, capsize=2, label='a=%d' % a)
ax[0].axvline(math.log2(97), color='gray', ls=':', lw=1); ax[0].text(math.log2(97) - 1.25, 0.45, 'k-D+1', color='gray')
ax[0].set_xticks([math.log2(M) for M in MSET['L1']]); ax[0].set_xticklabels(MSET['L1'])
ax[0].set_xlabel('Receivers M'); ax[0].set_ylabel('Instances with D-a common packets'); ax[0].set_ylim(-0.04, 1.06)
ax[0].legend(frameon=False, loc='lower left'); ax[0].set_title('(a) Binary representative design, LT caches', loc='left', fontsize=8)
aa = list(range(5))
ax[1].semilogy(aa, [2 ** (a + 1) for a in aa], color='#0072B2', marker='o', ms=4, lw=1.1, label='Guaranteed for every side information, 2^(a+1)')
ax[1].semilogy(aa, [97 + a for a in aa], color='#009E73', marker='D', ms=3.5, lw=1.1, ls='-.', label='Independent representatives, k-D+a+1')
ax[1].semilogy(aa, ach, color='#D55E00', marker='s', ms=4, lw=1.1, ls='--', label='Largest tested M served in all instances')
ax[1].semilogy(aa, [Mstar(2, 120, 24, a) for a in range(5)], color='#000000', marker='^', ms=4, lw=1.1, ls=':', label='First moment limit M*')
ax[1].set_xticks(aa); ax[1].set_xlabel('Private budget a'); ax[1].set_ylabel('Receivers'); ax[1].set_ylim(1, 3e8)
ax[1].legend(frameon=False, loc='upper left', fontsize=6.5); ax[1].set_title('(b) Binary field, k=120, D=24', loc='left', fontsize=8)
fig.tight_layout(); fig.savefig('results/lossless.pdf'); plt.close(fig)
# ---- figure: outer code ----
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.3))
S = sorted([r for r in X2A if (float(r['e']), float(r['lam']), int(r['M']), float(r['eta'])) == (0.01, 0.1, 16, 0.001)], key=lambda r: int(r['D']))
Dv = [int(r['D']) for r in S]
ax[0].step(Dv, [int(r['q2']) + 0.06 for r in S], where='mid', color='#0072B2', lw=1.2, label='GF(2)')
ax[0].step(Dv, [int(r['q4']) for r in S], where='mid', color='#D55E00', lw=1.2, ls='--', label='GF(4)')
ax[0].step(Dv, [int(r['q256']) - 0.06 for r in S], where='mid', color='#000000', lw=1.0, ls=':', label='GF(256) and counting limit')
ax[0].set_xlabel('Largest deficit D'); ax[0].set_ylabel('Smallest a2'); ax[0].legend(frameon=False, loc='lower right')
ax[0].set_title('(a) r=2, e=0.01, M=16, η=0.001', loc='left', fontsize=8); ax[0].yaxis.get_major_locator().set_params(integer=True)
ns = [c['n'] for c in X2C]; wd = 0.35
ax[1].bar([n - wd / 2 for n in ns], [c['priv_bin'] for c in X2C], wd, color='#0072B2', label='GF(2) design')
ax[1].bar([n + wd / 2 for n in ns], [c['priv_lim'] for c in X2C], wd, color='#BBBBBB', label='MDS code')
for c in X2C: ax[1].text(c['n'], max(c['priv_bin'], c['priv_lim']) + 0.25, 'a2=%d' % c['a2_bin'], ha='center', fontsize=7)
ax[1].set_xticks(ns); ax[1].set_xlabel('Common packets n'); ax[1].set_ylabel('Expected private packets, 16 receivers')
ax[1].legend(frameon=False); ax[1].set_title('(b) D=24, e=0.05, η=0.01', loc='left', fontsize=8)
fig.tight_layout(); fig.savefig('results/outer.pdf'); plt.close(fig)

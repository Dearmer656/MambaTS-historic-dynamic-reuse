"""Unit checks for pat347/rainlong_retr.py (run before any result): causal/bank masks, exact top-K vs brute force, shuffled control
(not a no-op; equals ordered when both sides share one permutation; preserves rows), summary order-invariance, trend features,
split integrity. usage: python pat347/test_rainlong.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rainlong_retr as R  # noqa: E402

tt, F, valid, raining, year = R.load()
rain = F[:, 0].copy()
ok = R.window_ok(valid)
fitrows = np.isin(year, R.SPLITS['fit']) & valid
mu, sd = F[fitrows].mean(0), F[fitrows].std(0)
Fz = (F - mu) / sd; Fz[~valid] = 0
cand = np.where(ok)[0]
O = {k: R.origins_of(k, ok, year) for k in R.SPLITS}
for k, v in O.items():
    yrs = set(year[v]) | set(year[v - R.QL + 1]) | set(year[v + R.H36])
    assert yrs <= set(R.SPLITS[k]), (k, yrs)
    assert ok[v].all()
assert not np.isin(year[np.concatenate([O[k] for k in O])], [2020]).any()
print('splits ok', {k: len(v) for k, v in O.items()})

rng = np.random.default_rng(0)
oe = np.sort(rng.choice(O['val'], 300, replace=False))
re, av = R.retrieve(Fz, cand, oe, list(R.BANKS))
for b, (idx, d) in re.items():
    s = cand[idx]
    m = av[b] >= R.K
    assert (s[m] + R.H36 <= oe[m, None]).all() and (s[m] > oe[m, None] - R.BANKS[b]).all(), b
print('causal + bank masks ok; min avail', {b: int(v.min()) for b, v in av.items()})

Rq = R.rows(Fz, oe[:20], -R.RW + 1, 0).reshape(20, -1)
for b in ('30d', '10y'):
    ov, kth = [], []
    for i, t in enumerate(oe[:20]):
        cs = cand[(cand + R.H36 <= t) & (cand > t - R.BANKS[b])]
        Rc = R.rows(Fz, cs, -R.RW + 1, 0).reshape(len(cs), -1)
        d = ((Rc - Rq[i]) ** 2).mean(1)
        top = set(cs[np.argsort(d, kind='stable')[:R.K]])
        ov.append(len(top & set(cand[re[b][0][i]])) / R.K)
        kth.append(abs(np.sort(d)[R.K - 1] - re[b][1][i].max()))
    print(f'exact top-K {b}: mean overlap {np.mean(ov):.4f} min {np.min(ov):.3f} max |kth d diff| {np.max(kth):.2e}')
    assert np.mean(ov) > 0.99 and np.max(kth) < 1e-3

o = oe[:50]; cj = cand[re['10y'][0][:50]]
stats = {}
S = R.summ(Fz, rain, O['fit'][:5000]); stats['summary'] = (S.mean(0), S.std(0) + 1e-6)
S2 = np.c_[S, R.trendf(F, rain, O['fit'][:5000])]; stats['trend'] = (S2.mean(0), S2.std(0) + 1e-6)
so = R.scores('ordered', Fz, rain, F, o, cj, 0, stats)
ss = R.scores('shuffled', Fz, rain, F, o, cj, 0, stats)
assert not np.allclose(so, ss), 'shuffled is a no-op'
orig = R.perms
R.perms = lambda seed, ends, role: orig(seed, np.zeros_like(ends), 0)     # one shared permutation for every window
assert np.allclose(R.scores('shuffled', Fz, rain, F, o, cj, 0, stats), so), 'shared permutation must equal ordered'
R.perms = orig
p = R.perms(1, o, 0)
assert (np.sort(p, 1) == np.arange(30)).all() and not (R.perms(1, o, 0) == R.perms(1, o, 1)).all() and (R.perms(1, o, 0) == R.perms(1, o, 0)).all()
assert not (R.perms(0, o, 0) == R.perms(1, o, 0)).all()
print('shuffled control ok (differs from ordered; = ordered under a shared permutation; deterministic, role/seed dependent)')

Fp = Fz.copy(); rp = rain.copy()
t = o[0]; seg = np.arange(t - 35, t - 5); pi = np.random.default_rng(1).permutation(30)
Fp[seg] = Fz[seg[pi]]; rp[seg] = rain[seg[pi]]
assert np.allclose(R.summ(Fz, rain, o[:1]), R.summ(Fp, rp, o[:1]))
print('summary order-invariant ok')

rr = np.zeros(200); rr[100 - 7] = 0.2; FF = np.zeros((200, 8)); FF[:, 1] = np.arange(200)
tr = R.trendf(FF, rr, np.array([100, 150]))
assert tr[0, 0] == 7 and tr[0, 1] == 0 and tr[1, 0] == 36 and tr[1, 1] == 1 and tr[0, 2] == 35
print('trend features ok')
print('ALL OK')

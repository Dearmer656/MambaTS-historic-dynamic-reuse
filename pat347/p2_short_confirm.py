"""PAT-347 P2 Task 2 step 3: independent short-range confirmation of the natural-neighbour tangent oracle (Lorenz-63).
Instruction: Linear comment 280fb718 (review 712bd00a). Fixed before any number of this run was seen (2026-12-03):
  - the original gate-1 verdict (N_lib 1e5, h <= 100) stays FAIL; this is a separate, pre-registered short-range test.
  - reference bank: the gate-1 library (seed 1), N_lib = 1e5 fixed. No sweep over the horizon cutoff.
  - NEW test queries: 200 independent trajectories (seed 100, never used before) x 20 query states every 50 samples; H = 50.
  - natural neighbour: nearest bank state a0 to x0 (Euclidean, full state); predictions P0 = a_h, P1 = a_h + delta0,
    P2 = a_h + J_h(a0) delta0 (variational equation along the reference; reference drift asserted).
  - gate: pass iff, for MSE and for MAE separately, ratio = sum P2 / sum min-baseline (the better of P0/P1 on the full sample for
    that metric) <= 0.9 and the 95% bootstrap CI upper bound < 1 (2000 resamples over the 200 independent trajectories).
  - also reported (no pass/fail): whether the earlier >90% reduction is reproduced (ratio <= 0.1), the ratio by lead range
    (1-25, 26-50) and |delta0| quartile, and the per-query tail shares.
  - only if the gate passes is the learning stage (pat347/p2_lorenz_learn.py) run.
usage: python pat347/p2_short_confirm.py  (numpy; CPU)"""
import json

import numpy as np

from p2_common import N_LIB, library, nearest, queries, ratio_ci, tangent

H, SEED, NT = 50, 100, 200
X0, Xh, tid = queries(SEED, NT, H)
lib = library(N_LIB, 200)
nn = nearest(X0, lib[:N_LIB])
assert nn.max() < N_LIB and len(lib) >= N_LIB + H
a0 = lib[nn]
d0 = X0 - a0
ah = np.stack([lib[nn + h] for h in range(1, H + 1)], 1)
Jd, _ = tangent(a0, d0, H, ah=ah)
P = {'P0': ah, 'P1': ah + d0[:, None], 'P2': ah + Jd}
err = {'MSE': {k: ((v - Xh) ** 2).mean(-1) for k, v in P.items()}, 'MAE': {k: np.abs(v - Xh).mean(-1) for k, v in P.items()}}
nd = np.linalg.norm(d0, axis=1)
print(f'test queries {len(X0)} from {NT} new trajectories (seed {SEED}); median |delta0| {np.median(nd):.4f}', flush=True)
out, ok = {}, True
for m, e in err.items():
    tot = {k: v.sum(1) for k, v in e.items()}                                   # per-query sum over h = 1..H
    base = 'P0' if tot['P0'].sum() <= tot['P1'].sum() else 'P1'
    r, ci = ratio_ci(tot['P2'], tot[base], tid, NT)
    passed = bool(r <= 0.9 and ci[1] < 1)
    ok &= passed
    s = np.sort(tot['P2'])[::-1]
    out[m] = dict(base=base, ratio=r, ci=ci.tolist(), passed=passed, mean={k: float(v.mean()) for k, v in e.items()},
                  reproduces_90pct=bool(r <= 0.1), top1=float(s[0] / s.sum()), top20=float(s[:20].sum() / s.sum()),
                  worse=float((tot['P2'] > tot[base]).mean()))
    print(f'{m} h1-{H}: P0 {out[m]["mean"]["P0"]:.5f} P1 {out[m]["mean"]["P1"]:.5f} P2 {out[m]["mean"]["P2"]:.5f} | P2/{base} {r:.4f} '
          f'[{ci[0]:.4f}, {ci[1]:.4f}] -> {"pass" if passed else "fail"} | >=90% reduction reproduced: {r <= 0.1} | P2 share top1 '
          f'{out[m]["top1"]:.3f} top20 {out[m]["top20"]:.3f} | P2 worse than {base} in {100 * out[m]["worse"]:.1f}% of queries', flush=True)
    q = np.quantile(nd, [0, .25, .5, .75, 1])
    for lo, hi in ((0, 25), (25, 50)):
        row = []
        for b in range(4):
            mk = (nd >= q[b]) & (nd <= q[b + 1])
            rb, cb = ratio_ci(e['P2'][mk, lo:hi].sum(1), e[base][mk, lo:hi].sum(1), tid[mk], NT)
            row.append(f'{rb:.3f} [{cb[0]:.3f},{cb[1]:.3f}]')
            out[m][f'h{lo + 1}-{hi}_q{b + 1}'] = [rb, cb.tolist()]
        print(f'   h{lo + 1}-{hi} by |delta0| quartile {np.round(q, 3).tolist()}: ' + ' | '.join(row), flush=True)
out['GATE'] = bool(ok)
print(f'SHORT-RANGE GATE (N_lib 1e5, h <= 50, new trajectories, MSE and MAE): {"PASS" if ok else "FAIL"}')
json.dump(out, open('pat347/p2/short_confirm.json', 'w'), indent=1)
np.savez('pat347/p2/short_confirm.npz', X0=X0, nn=nn, d0=d0, tid=tid, **{f'{m}_{k}': v for m, e in err.items() for k, v in e.items()})

"""PAT-347 P2 Task 2 step 1-2 (review comment 712bd00a; instruction comment 280fb718): tail audit of the gate-1 tangent oracle.
Report only (no pass/fail; the gate-1 verdict N_lib 1e5, h <= 100 = FAIL stays as is).
Data: the saved gate-1 arrays pat347/p2/lorenz_oracle.npz, plus a bit-identical regeneration of the N_lib = 1e5 test set
(asserted against the saved per-query errors) for the replay.
  1. contribution of the top 1 / 5 / 20 queries and top 1 / 5 trajectories to the oracle (P2) SSE; share of queries where P2 is
     worse than the better baseline; per-query MSE quantiles of P0 / P1 / P2; nearest-neighbour distance monotonicity over the
     three nested libraries. For h 1-100 and h 1-50.
  2. replay of the 10 worst N_lib = 1e5 queries (by P2 SSE, h 1-100): x0, a0, delta0, true deviation x_h - a_h, J_h delta0,
     error curves; checks: reference drift (assert), finer integration (20 substeps) and central finite differences of the flow
     map for J_h; linearisation error of the true finite deviation at delta0 scaled by s = 1, 0.1, 0.01 (if it is finite-deviation
     nonlinearity, the relative error falls ~ linearly in s).
usage: python pat347/p2_tail_audit.py  (numpy + matplotlib; CPU)"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from p2_common import library, nearest, queries, rk4, tangent

z = np.load('pat347/p2/lorenz_oracle.npz')
NS = (10_000, 100_000, 1_000_000)
tid = np.repeat(np.arange(200), 20)
out = {}
for H in (100, 50):
    for N in NS:
        sse = {p: z[f'{N}_se_{p}'][:, :H].sum(1) for p in ('P0', 'P1', 'P2')}          # per-query SSE (se = mean over 3 dims)
        base = 'P0' if sse['P0'].sum() <= sse['P1'].sum() else 'P1'
        tot = sse['P2'].sum()
        s = np.sort(sse['P2'])[::-1]
        tr = np.sort(np.bincount(tid, weights=sse['P2'], minlength=200))[::-1]
        rest = sse['P2'][np.argsort(sse['P2'])[:-20]].sum() / sse[base][np.argsort(sse['P2'])[:-20]].sum()
        r = dict(base=base, top1=s[:1].sum() / tot, top5=s[:5].sum() / tot, top20=s[:20].sum() / tot,
                 traj1=tr[:1].sum() / tot, traj5=tr[:5].sum() / tot, worse=float((sse['P2'] > sse[base]).mean()),
                 ratio_all=tot / sse[base].sum(), ratio_wo_top20=rest,
                 q={p: np.quantile(v / H, [.5, .9, .99, .999, 1]).tolist() for p, v in sse.items()})
        out[f'{N}_h{H}'] = r
        print(f'N_lib {N:>8} h1-{H}: P2/{base} {r["ratio_all"]:.3f} (without top-20 queries {rest:.3f}) | P2 SSE share top1 '
              f'{r["top1"]:.3f} top5 {r["top5"]:.3f} top20 {r["top20"]:.3f} | top traj1 {r["traj1"]:.3f} traj5 {r["traj5"]:.3f} | '
              f'P2 worse than {base} in {100 * r["worse"]:.1f}% of queries', flush=True)
        for p in ('P0', 'P1', 'P2'):
            print(f'    per-query MSE quantiles 50/90/99/99.9/max {p}: ' + ' '.join(f'{x:.3g}' for x in r['q'][p]))
nd = np.stack([z[f'{N}_nd'] for N in NS])
mono = [(nd[1] <= nd[0] + 1e-12).mean(), (nd[2] <= nd[1] + 1e-12).mean()]
print(f'NN distance monotone (1e5 <= 1e4, 1e6 <= 1e5): {mono[0]:.4f} {mono[1]:.4f}; medians {np.median(nd, 1).round(4).tolist()}')
out['nn_monotone'] = mono

# ---- replay of the 10 worst queries at N_lib = 1e5 ----
N, HM = 100_000, 200
X0, Xh, _ = queries(0, 200, HM)
lib = library(N, HM)
assert np.array_equal(library(10_000, HM), lib[:10_000 + HM]), 'libraries are not nested'
nn = nearest(X0, lib[:N])
a0 = lib[nn]
d0 = X0 - a0
assert np.allclose(np.linalg.norm(d0, axis=1), z[f'{N}_nd'], rtol=0, atol=1e-12), 'regenerated neighbours differ from gate 1'
ah = np.stack([lib[nn + h] for h in range(1, HM + 1)], 1)
sse2 = z[f'{N}_se_P2'][:, :100].sum(1)
worst = np.argsort(sse2)[::-1][:10]
w = worst
Jd, Js = tangent(a0[w], d0[w], HM, ah=ah[w])                                         # asserts reference drift
se2 = ((ah[w] + Jd - Xh[w]) ** 2).mean(-1)
assert np.allclose(se2, z[f'{N}_se_P2'][w], rtol=1e-9, atol=1e-12), 'replay does not reproduce the saved oracle errors'
_, Js20 = tangent(a0[w], d0[w], HM, sub=20)
eps = 1e-6
Jfd = np.empty((len(w), HM, 3, 3))
for k in range(3):
    e = np.zeros(3); e[k] = eps
    xp, xm = a0[w] + e, a0[w] - e
    for h in range(HM):
        xp, xm = rk4(xp), rk4(xm)
        Jfd[:, h, :, k] = (xp - xm) / (2 * eps)
true_d = Xh[w] - ah[w]
rows = []
for s in (1.0, 0.1, 0.01):                                                            # finite-deviation nonlinearity check
    x = a0[w] + s * d0[w]
    lin_err = np.empty((len(w), HM))
    for h in range(HM):
        x = rk4(x)
        dd = x - ah[w][:, h]
        lin_err[:, h] = np.linalg.norm(dd - s * Jd[:, h], axis=1) / np.maximum(np.linalg.norm(dd, axis=1), 1e-300)
    rows.append(lin_err)
nrm = lambda a: np.linalg.norm(a, axis=-1)
rel20 = np.linalg.norm(Js20 - Js, axis=(-2, -1)) / np.linalg.norm(Js, axis=(-2, -1))
relfd = np.linalg.norm(Jfd - Js, axis=(-2, -1)) / np.linalg.norm(Js, axis=(-2, -1))
case = []
print('\nworst 10 queries (N_lib 1e5, by oracle SSE h1-100); h* = first lead where the oracle error exceeds the P0 error')
for i, q in enumerate(w):
    e0, e2 = nrm(ah[w][i] - Xh[w][i]), nrm(ah[w][i] + Jd[i] - Xh[w][i])
    hs = int(np.argmax(e2 > e0)) + 1 if (e2 > e0).any() else -1
    sv = np.linalg.svd(Js[i, [24, 49, 99]], compute_uv=False)[:, 0]
    c = dict(q=int(q), traj=int(q // 20), share=float(sse2[q] / sse2.sum()), d0=float(nrm(d0[w][i])), a0=a0[w][i].tolist(),
             x0=X0[w][i].tolist(), h_star=hs, svJ_25_50_100=sv.tolist(),
             true_dev_25_50_100=[float(nrm(true_d[i, h])) for h in (24, 49, 99)],
             lin_dev_25_50_100=[float(nrm(Jd[i, h])) for h in (24, 49, 99)],
             linerr_h50_s1_s01_s001=[float(r[i, 49]) for r in rows], linerr_h100_s1_s01_s001=[float(r[i, 99]) for r in rows],
             J_rel_sub20_max_h100=float(rel20[i, :100].max()), J_rel_fd_max_h100=float(relfd[i, :100].max()))
    case.append(c)
    print(f'  q {q:4d} (traj {q // 20:3d}) share {100 * c["share"]:.1f}% |d0| {c["d0"]:.3f} a0 {np.round(a0[w][i], 2).tolist()} h* {hs:3d} | '
          f'sigma_max(J) h25/50/100 {np.round(sv, 1).tolist()} | |true dev| {np.round(c["true_dev_25_50_100"], 3).tolist()} '
          f'|J d0| {np.round(c["lin_dev_25_50_100"], 3).tolist()} | lin. rel. err h50 s=1/.1/.01 '
          f'{np.round(c["linerr_h50_s1_s01_s001"], 4).tolist()} h100 {np.round(c["linerr_h100_s1_s01_s001"], 4).tolist()} | '
          f'J check sub20 {c["J_rel_sub20_max_h100"]:.1e} FD {c["J_rel_fd_max_h100"]:.1e}', flush=True)
out['worst'] = case
json.dump(out, open('pat347/p2/tail_audit.json', 'w'), indent=1)
np.savez('pat347/p2/tail_audit.npz', worst=w, x0=X0[w], a0=a0[w], d0=d0[w], true_dev=true_d, lin_dev=Jd, J=Js, J20=Js20, Jfd=Jfd,
         linerr=np.stack(rows))
fig, ax = plt.subplots(2, 5, figsize=(20, 7), sharex=True)
hh = np.arange(1, HM + 1)
for i, a in enumerate(ax.flat):
    a.semilogy(hh, nrm(true_d[i]), label='|true deviation|')
    a.semilogy(hh, nrm(Jd[i]), '--', label='|J_h d0|')
    a.semilogy(hh, nrm(ah[w][i] - Xh[w][i]), label='error P0 (retrieve)')
    a.semilogy(hh, nrm(ah[w][i] + Jd[i] - Xh[w][i]), label='error P2 (tangent)')
    a.axvline(100, color='gray', lw=0.5); a.axvline(50, color='gray', lw=0.5, ls=':')
    a.set_title(f'q {w[i]} share {100 * case[i]["share"]:.0f}% |d0| {case[i]["d0"]:.2f}', fontsize=9)
ax[0, 0].legend(fontsize=7); [a.set_xlabel('lead h (samples, dt 0.01)') for a in ax[1]]
plt.tight_layout(); plt.savefig('pat347/p2/tail_audit_worst10.png', dpi=110)
print('saved pat347/p2/tail_audit.{json,npz}, tail_audit_worst10.png')

"""PAT-347 real-world failure-case audit (review 46befb07, section 2-3). Exploratory (the old test split has been seen); nothing here
is used for tuning or a gate. Seed 0 checkpoints of cand_mlp and dyn; r = arm 'zero'.
  g_i = (|e_i|^2 - |e_i - c_i|^2) / H, e = Y - r, c = prediction - r (i = one (origin, channel) query). Reported: mean g (= MSE gain),
  sum of positive and of negative parts (must add up), share of queries made worse, g quantiles P1/P5/P50/P95/P99, share of the
  model SSE and of the net degradation from the worst 1% / 5% queries, gain per 32-step patch.
  cases (fixed rules): top 20 most negative g, top 20 most positive g, top 20 largest model MSE, 10 random; also the 20 most negative
  and positive g_dyn - g_cand. Overlapping windows are merged into events: same channel and origins < 96 apart -> keep the extreme.
  per case: plot (X, top-3 candidates R'/V, Y, r, cand_mlp, dyn, per-step correction c and residual e) and a table (candidate
  index / lag / type / pi / m / shape cosine, query and candidate std, level gap, |delta_0|, |true deviation| (patch 3), dhat cosine
  and norm ratio) plus descriptive tags: small |delta_0| but large future divergence, near-constant query, extreme values, jump
  after the origin, low correctable weight, transport amplification.
  risk buckets: features observable at prediction time (top-candidate shape cosine, correctable weight sum pi m, pi-weighted
  dispersion of the candidate continuations, std of the last 32 query steps); thresholds = terciles on the VALIDATION split; test g
  per bucket. Cause labels on the cases use the future and are post-hoc descriptions only.
usage: python -m pat347.ct_audit DATASET"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from pat347 import ct_data as cd
from pat347 import fc_official as fc
from pat347.ct_model import CT

H = 96


def gstats(g, mse, psse_m, psse_r):
    neg, pos = g[g < 0].sum(), g[g > 0].sum()
    assert abs((neg + pos) - g.sum()) < 1e-6 * (1 + abs(g).sum())
    o = np.argsort(g)                                                            # most negative first
    sse = mse * H
    k1, k5 = max(1, len(g) // 100), max(1, len(g) // 20)
    return dict(mean_g=float(g.mean()), pos=float(pos / len(g)), neg=float(neg / len(g)), worse=float((g < 0).mean()),
                q=np.quantile(g, [.01, .05, .5, .95, .99]).tolist(),
                worst1_sse=float(sse[np.argsort(-mse)[:k1]].sum() / sse.sum()), worst5_sse=float(sse[np.argsort(-mse)[:k5]].sum() / sse.sum()),
                worst1_neg=float(g[o[:k1]].sum() / min(neg, -1e-12)), worst5_neg=float(g[o[:k5]].sum() / min(neg, -1e-12)),
                patch_gain=((psse_r - psse_m).mean(0) / 32).tolist())


def events(idx, score, t, C, n=20):
    """greedy: walk queries by |score| descending, keep one per (channel, 96-step neighbourhood)."""
    kept = []
    for i in idx:
        o, c = divmod(int(i), C)
        if all(not (c == c2 and abs(int(t[o]) - int(t[o2])) < H) for o2, c2 in kept):
            kept.append((o, c))
        if len(kept) == n:
            break
    return [o * C + c for o, c in kept]


def main(ds):
    dev = 'cuda'
    base = f'pat347/ct/{ds}'
    os.makedirs(f'{base}/audit', exist_ok=True)
    Z = {a: np.load(f'{base}/{a}_s0.npz') for a in ('zero', 'cand_mlp', 'dyn')}
    t, C = Z['zero']['test_t'], int(Z['zero']['C'])
    rep = {}
    for a in ('cand_mlp', 'dyn'):
        rep[a] = gstats(Z[a]['g'], Z[a]['mse'], Z[a]['psse'], Z['zero']['psse'])
        s = rep[a]
        print(f'{ds} {a} vs r: mean g {s["mean_g"]:+.5f} = pos {s["pos"]:+.5f} + neg {s["neg"]:+.5f} | worse {100 * s["worse"]:.1f}% | g q1/5/50/95/99 '
              f'{np.round(s["q"], 4).tolist()} | worst 1%/5% queries: {100 * s["worst1_sse"]:.1f}/{100 * s["worst5_sse"]:.1f}% of SSE, '
              f'{100 * s["worst1_neg"]:.1f}/{100 * s["worst5_neg"]:.1f}% of net degradation | gain per patch {np.round(s["patch_gain"], 5).tolist()}', flush=True)
    # ---- risk buckets (val thresholds) ----
    S = fc.Series(ds, './dataset', dev)
    rkr, _ = cd.load_rkr(H, dev)
    pt = cd.ptype(S, dev)
    F = {}
    for sp in ('val', 'test'):
        o = cd.origins(S, sp, H)
        M = cd.meta_split(S, rkr, o, H)
        feats = {k: [] for k in ('cos1', 'w', 'disp', 'recent')}
        for i in range(0, len(M['t']), 2048):
            idx = torch.arange(i, min(len(M['t']), i + 2048))
            tt, cc, s = M['t'][idx].to(dev), M['c'][idx].to(dev), M['s'][idx].to(dev).long()
            pi = M['pi'][idx].to(dev)
            A = cd.arrays(S, tt, cc, s, H, pt)
            rn = (pi[..., None] * A['Vn']).sum(1)
            feats['disp'].append((pi[..., None] * (A['Vn'] - rn[:, None]) ** 2).sum(1).mean(1).sqrt().cpu())
            feats['recent'].append(A['Xn'][:, -32:].std(1).cpu())
        F[sp] = dict(cos1=M['cos1'].numpy(), w=(M['pi'] * M['m']).sum(1).numpy(), disp=torch.cat(feats['disp']).numpy(),
                     recent=torch.cat(feats['recent']).numpy())
        if sp == 'test':
            Mt = M
    assert np.allclose(F['test']['w'], Z['zero']['w'], atol=1e-5), 'test metadata differs from the training run'
    rep['buckets'] = {}
    for f in ('cos1', 'w', 'disp', 'recent'):
        q = np.quantile(F['val'][f], [1 / 3, 2 / 3])
        b = np.digitize(F['test'][f], q)
        row = []
        for k in range(3):
            mk = b == k
            row.append({a: dict(n=int(mk.sum()), g=float(Z[a]['g'][mk].mean()), worse=float((Z[a]['g'][mk] < 0).mean()),
                                r_mse=float(Z['zero']['mse'][mk].mean())) for a in ('cand_mlp', 'dyn')})
        rep['buckets'][f] = dict(thr=q.tolist(), rows=row)
        print(f'  bucket {f:6s} (val terciles {np.round(q, 3).tolist()}): ' + ' | '.join(
            f'T{k + 1} n {row[k]["dyn"]["n"]} r MSE {row[k]["dyn"]["r_mse"]:.3f} g cand {row[k]["cand_mlp"]["g"]:+.4f} dyn {row[k]["dyn"]["g"]:+.4f} '
            f'worse dyn {100 * row[k]["dyn"]["worse"]:.0f}%' for k in range(3)), flush=True)
    # ---- cases ----
    rng = np.random.default_rng(0)
    gd, gc = Z['dyn']['g'], Z['cand_mlp']['g']
    sel = {'neg_dyn': events(np.argsort(gd), gd, t, C), 'pos_dyn': events(np.argsort(-gd), gd, t, C),
           'worst_dyn': events(np.argsort(-Z['dyn']['mse']), gd, t, C), 'neg_cand': events(np.argsort(gc), gc, t, C),
           'dyn_minus_cand_neg': events(np.argsort(gd - gc), gd - gc, t, C), 'dyn_minus_cand_pos': events(np.argsort(-(gd - gc)), gd - gc, t, C),
           'random': rng.choice(len(gd), 10, replace=False).tolist()}
    nets = {}
    for a in ('cand_mlp', 'dyn'):
        n = CT(a).to(dev).eval(); n.load_state_dict(torch.load(f'{base}/{a}_s0.pt', map_location=dev)); nets[a] = n
    vthr = dict(d0=float(np.median(F['val']['recent'])))
    cases = {}
    for name, ids in sel.items():
        cases[name] = []
        for qi in ids:
            idx = torch.tensor([qi])
            tt, cc, s = Mt['t'][idx].to(dev), Mt['c'][idx].to(dev), Mt['s'][idx].to(dev).long()
            pi, m = Mt['pi'][idx].to(dev), Mt['m'][idx].to(dev)
            A = cd.arrays(S, tt, cc, s, H, pt)
            with torch.no_grad():
                out = {a: n(A['Xn'], A['Rn'], A['Vn'], pi, m, need_dhat=True) for a, n in nets.items()}
            sq, mq = float(A['sq'][0]), float(A['mq'][0])
            den = lambda v: (v * sq + mq).cpu().numpy().ravel()
            Y = A['Y'][0].cpu().numpy(); X = den(A['Xn'])
            rr = den((pi[..., None] * A['Vn']).sum(1))
            P = {a: den(o[0]) for a, o in out.items()}
            top = torch.argsort(pi[0], descending=True)[:3].tolist()
            d0 = (A['Xn'][0, -32:] - A['Rn'][0, :, -32:])
            tru = ((A['Y'][0] - mq) / sq).view(3, 32)[None] - A['Vn'][0].view(-1, 3, 32)
            cinfo = []
            mu, sd = S.ws
            for j in top:
                sj = int(s[0, j])
                dh = out['dyn'][1][0, j]
                cinfo.append(dict(j=j, lag=int(tt[0]) - sj, type=['daily', 'weekly', 'shape'][0 if j < 8 else 1 if j < 16 else 2],
                                  pi=float(pi[0, j]), m=bool(m[0, j]), cand_sd=float(sd[sj, int(cc[0])]), q_sd=sq,
                                  level_gap=float(abs(mu[sj, int(cc[0])] - mq) / max(sq, 0.01)), d0=float(d0[j].norm()),
                                  true3=float(tru[j, 2].norm()),
                                  cos3=float((dh[2] @ tru[j, 2]) / (dh[2].norm() * tru[j, 2].norm()).clamp_min(1e-12)) if float(dh[2].norm()) > 1e-8 else None,
                                  ratio3=float(dh[2].norm() / tru[j, 2].norm().clamp_min(1e-8))))
            e, gq = Y - rr, float(gd[qi])
            dX = np.abs(np.diff(X)); jump = float(np.abs(np.diff(np.r_[X[-1], Y])).max())
            amp = max(c['ratio3'] * c['true3'] / max(c['d0'], 1e-8) for c in cinfo)
            tags = [k for k, v in dict(small_d0_large_future=cinfo[0]['d0'] < np.median(d0.norm(dim=1).cpu().numpy()) and cinfo[0]['true3'] > 3 * cinfo[0]['d0'],
                                       near_constant=sq < 0.05, extreme=float(np.abs(Y).max()) > 4, jump_after_origin=jump > max(1.0, 5 * float(np.median(dX))),
                                       low_weight=float((pi * m).sum()) < 0.5, amplification=amp > 3).items() if v]
            rms_e = float(np.sqrt((e ** 2).mean()))
            cause = ('post_origin_disturbance' if 'jump_after_origin' in tags else
                     'retrieval_wrong' if rms_e > np.sqrt(np.quantile(Z['zero']['mse'], 0.9)) else
                     'correction_wrong' if gq < 0 else 'other')
            o, c = divmod(qi, C)
            rec = dict(q=int(qi), origin=int(t[o]), channel=int(c), g_dyn=gq, g_cand=float(gc[qi]), mse_r=float(Z['zero']['mse'][qi]),
                       mse_dyn=float(Z['dyn']['mse'][qi]), w=float((pi * m).sum()), tags=tags, cause_posthoc=cause, cand=cinfo)
            cases[name].append(rec)
            if name != 'random' or len(cases[name]) <= 4:
                fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
                xs, ys = np.arange(-96, 0), np.arange(96)
                ax[0].plot(xs, X, 'k', lw=1, label='X'); ax[0].plot(ys, Y, 'k', lw=2, label='Y')
                ax[0].plot(ys, rr, 'C0', label='r'); ax[0].plot(ys, P['cand_mlp'], 'C1', label='cand_mlp'); ax[0].plot(ys, P['dyn'], 'C2', label='dyn')
                for k, ci_ in enumerate(cinfo):
                    j = ci_['j']
                    ax[0].plot(xs, den(A['Rn'][:, j]), ':', color=f'C{k + 3}', lw=0.8)
                    ax[0].plot(ys, den(A['Vn'][:, j]), '--', color=f'C{k + 3}', lw=0.8, label=f'cand {j} ({ci_["type"]}, pi {ci_["pi"]:.2f}, m {int(ci_["m"])})')
                ax[0].legend(fontsize=6, ncol=3); ax[0].axvline(0, color='gray', lw=0.5)
                ax[1].plot(ys, e, 'k', label='e = Y - r'); ax[1].plot(ys, P['cand_mlp'] - rr, 'C1', label='c cand_mlp'); ax[1].plot(ys, P['dyn'] - rr, 'C2', label='c dyn')
                for x_ in (32, 64):
                    ax[1].axvline(x_, color='gray', lw=0.5)
                ax[1].legend(fontsize=7); ax[1].axhline(0, color='gray', lw=0.5)
                ax[0].set_title(f'{ds} {name}: origin {rec["origin"]} ch {c} | g dyn {gq:+.3f} cand {rec["g_cand"]:+.3f} | w {rec["w"]:.2f} | {",".join(tags)} | {cause}', fontsize=8)
                plt.tight_layout(); plt.savefig(f'{base}/audit/{name}_{len(cases[name]):02d}.png', dpi=80); plt.close(fig)
        cnt = {}
        for rcd in cases[name]:
            for tg in rcd['tags'] + [rcd['cause_posthoc']]:
                cnt[tg] = cnt.get(tg, 0) + 1
        print(f'  cases {name}: {len(cases[name])} events | tags/causes {cnt}', flush=True)
    rep['cases'] = cases
    json.dump(rep, open(f'{base}/audit/audit.json', 'w'), indent=1)
    print(f'saved {base}/audit/')


if __name__ == '__main__':
    main(sys.argv[1])

"""PAT-347 P2 learning stage: PaTH / Lie as a state-transition operator acting directly on the deviation (no Transformer).
Instruction: Linear comment 280fb718. Run ONLY if the short-range gate (pat347/p2_short_confirm.py, N_lib 1e5, h <= 50) PASSED.
Fixed before any number of this stage was seen (2026-12-03):
  data: Lorenz-63 (sigma 10, rho 28, beta 8/3, dt 0.01, RK4 10 substeps). Reference bank = the gate-1 library (seed 1),
     N_lib = 1e5 states, continuations a_1..a_H from the bank (always available at prediction time). H = 50.
     Query trajectories are independent of the bank and of each other: train seed 101 (1000 traj x 20 queries = 20000),
     val seed 102 (200 x 20 = 4000), test seed 100 (= the short-range gate test set, 200 x 20 = 4000).
     a0 = nearest bank state to x0 (full state; bank only, so no train/val crossing), delta0 = x0 - a0, prediction yhat_h = a_h + dhat_h.
  groups (all learned groups start at identity dhat_h = delta0, exactly except PaTH which starts at beta ~ 0.005):
     retrieve    dhat_h = 0                                                       (no parameters)
     mlp         dhat_h = delta0 + s_d * f(delta0/s_d, ã_0..ã_h (later positions zeroed), h/H)  ordinary nonlinear correction;
                 sees a_0..a_h, a superset of what the recursions below see (dhat_h of a recursion depends on a_0..a_{h-1})
     dyn_matrix  dhat_{h+1} = (I + M(ã_h)) dhat_h, M free 3x3                      (generator net g: 3 -> 64 -> 64 -> 9)
     path        dhat_{h+1} = (I - beta_h w_h w_h^T) dhat_h, |w_h| = 1, beta_h = 2 sigmoid(.) in (0, 2)  (net 3 -> 64 -> 64 -> 4)
     lie         dhat_{h+1} = exp(K_h + S_h) dhat_h, K = (G - G^T)/2 skew, S = (G + G^T)/2 symmetric, G = g(ã_h) a FREE 3x3
                 generator (same net as dyn_matrix). K + S = G, so lie vs dyn_matrix isolates exp(G) vs I + G, not the K/S split;
                 mean |K|_F and |S|_F are reported.
     ã = (a - mean_bank) / std_bank (same state normalisation for every net); s_d = rms of train delta0. MLP hidden 2 x 64, tanh.
     references (no training): identity dhat_h = delta0, S-map (local linear fit of bank continuations, 20 nearest bank neighbours
     of a0 at least 200 samples away from it, ridge 1e-6), tangent J_h(a0) delta0.
  training (identical for all learned groups): loss = MSE of yhat_h vs x_h over h = 1..H (prediction supervision only),
     Adam lr 1e-3, batch 256, 40 epochs, grad-norm clip 10, the best-val epoch is kept; seeds 0, 1, 2. Test is never used for
     selection. Smoke (seed 0, 2 epochs, train/val only, no test) must pass first: exact identity start, finite losses.
  acceptance (comment 280fb718):
     entry check: tangent MSE gain over identity on test must be > 0, else the recovery share is undefined -> stop.
     PaTH (or Lie) is supported iff in all 3 seeds (a) its MSE gain over identity >= 50% of the tangent gain, and (b) its test
     MSE <= 0.97 x that of mlp, dyn_matrix (same seed) and S-map. MAE, tail share (top 1% queries), per-lead MSE, direction cosine
     and norm ratio of dhat_h vs the true deviation, and growth vs shrink samples (|x_H - a_H| > |delta0|) are reported, no pass/fail.
     If mlp or dyn_matrix does as well, report "direct deviation transport works" (if it beats retrieve) without a structural claim.
usage: python -m pat347.p2_lorenz_learn prep | smoke | run KIND SEED | report"""
import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(__file__))
from p2_common import LIB_SEED, N_LIB, library, nearest, queries, ratio_ci, tangent  # noqa: E402

H = 50
OUT = 'pat347/p2/learn'
DATA = f'{OUT}/data.npz'
KINDS = ('mlp', 'dyn_matrix', 'path', 'lie')
SEEDS = (0, 1, 2)
SPLITS = {'train': (101, 1000), 'val': (102, 200), 'test': (100, 200)}


def prep():
    seeds = [s for s, _ in SPLITS.values()]
    assert len(set(seeds + [LIB_SEED, 0])) == len(seeds) + 2, 'query seeds must differ from each other, the bank and the gate-1 test'
    os.makedirs(OUT, exist_ok=True)
    lib = library(N_LIB, 200)
    d = dict(mu=lib[:N_LIB].mean(0), sd=lib[:N_LIB].std(0))
    for sp, (seed, nt) in SPLITS.items():
        X0, Xh, tid = queries(seed, nt, H)
        nn_ = nearest(X0, lib[:N_LIB])
        a = np.stack([lib[nn_ + h] for h in range(0, H + 1)], 1)                # a_0..a_H [Q, H+1, 3]
        d[f'{sp}_a'], d[f'{sp}_d0'], d[f'{sp}_x'], d[f'{sp}_tid'], d[f'{sp}_j'] = a, X0 - a[:, 0], Xh, tid, nn_
        print(f'{sp}: {len(X0)} queries from {nt} trajectories (seed {seed}), median |delta0| {np.median(np.linalg.norm(X0 - a[:, 0], axis=1)):.4f}',
              flush=True)
    sc = json.load(open('pat347/p2/short_confirm.json'))
    z = np.load('pat347/p2/short_confirm.npz')
    assert np.array_equal(z['nn'], d['test_j']) and np.array_equal(z['d0'], d['test_d0']), 'test set differs from the short-range gate'
    assert np.allclose(z['X0'], d['test_a'][:, 0] + d['test_d0'], rtol=0, atol=1e-12), 'test X0 differs from the short-range gate'
    assert sc['GATE'], 'short-range gate did not pass: the learning stage must not run'
    # references on test: tangent (drift-checked) and S-map
    Jd, _ = tangent(d['test_a'][:, 0], d['test_d0'], H, ah=d['test_a'][:, 1:])
    d['test_tangent'] = Jd
    j = d['test_j']
    nb = np.empty((len(j), 20), dtype=np.int64)
    cand = lib[:N_LIB]
    for i in range(0, len(j), 200):                                              # 20 nearest bank states to a0, >= 200 samples away
        dd = ((cand[j[i:i + 200]][:, None] - cand[None]) ** 2).sum(-1)
        dd[np.abs(np.arange(N_LIB)[None] - j[i:i + 200, None]) < 200] = np.inf
        nb[i:i + 200] = np.argpartition(dd, 20, axis=1)[:, :20]
    dX = cand[nb] - cand[j][:, None]
    A = dX.transpose(0, 2, 1) @ dX + 1e-6 * np.eye(3)
    sm = np.empty((len(j), H, 3))
    for h in range(1, H + 1):
        dY = lib[nb + h] - lib[j + h][:, None]
        M = np.linalg.solve(A, dX.transpose(0, 2, 1) @ dY).transpose(0, 2, 1)   # dY ~ M dX
        sm[:, h - 1] = (M @ d['test_d0'][..., None])[..., 0]
    d['test_smap'] = sm
    np.savez(DATA, **d)
    print('saved', DATA)


def load(sp, z):
    t = lambda k: torch.tensor(z[f'{sp}_{k}'], dtype=torch.float32)
    a = torch.tensor((z[f'{sp}_a'] - z['mu']) / z['sd'], dtype=torch.float32)  # normalised reference path
    dev = torch.tensor(z[f'{sp}_x'] - z[f'{sp}_a'][:, 1:], dtype=torch.float32)  # true deviation x_h - a_h (float64 difference)
    return dict(a=a, d0=t('d0'), dev=dev)


def mlp(i, o):
    m = nn.Sequential(nn.Linear(i, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, o))
    nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)
    return m


class Op(nn.Module):
    def __init__(self, kind, s_d):
        super().__init__()
        self.kind, self.s_d = kind, s_d
        self.net = {'mlp': lambda: mlp(3 + 3 * (H + 1) + 1, 3), 'dyn_matrix': lambda: mlp(3, 9), 'lie': lambda: mlp(3, 9),
                    'path': lambda: mlp(3, 4)}[kind]()
        if kind == 'mlp':
            mask = torch.tril(torch.ones(H, H + 1), diagonal=1)                     # row h-1 (lead h) sees a_0..a_h
            self.register_buffer('mask', mask)

    def forward(self, a, d0, stats=None):
        B = len(d0)
        if self.kind == 'mlp':
            am = a[:, None] * self.mask[None, :, :, None]                          # [B, H, H+1, 3]
            hh = torch.arange(1, H + 1, dtype=a.dtype)[None, :, None].expand(B, H, 1) / H
            inp = torch.cat([(d0 / self.s_d)[:, None].expand(B, H, 3), am.reshape(B, H, -1), hh], -1)
            return d0[:, None] + self.s_d * self.net(inp)
        d, out = d0, []
        for h in range(H):
            z = self.net(a[:, h])
            if self.kind == 'dyn_matrix':
                d = d + (z.view(B, 3, 3) @ d[..., None])[..., 0]
            elif self.kind == 'lie':
                G = z.view(B, 3, 3)
                if stats is not None:
                    stats['K'] += float(((G - G.transpose(1, 2)) / 2).norm(dim=(1, 2)).sum()); stats['S'] += float(((G + G.transpose(1, 2)) / 2).norm(dim=(1, 2)).sum())
                    stats['n'] += B
                d = (torch.linalg.matrix_exp(G) @ d[..., None])[..., 0]
            else:
                w = nn.functional.normalize(z[:, :3] + torch.tensor([1.0, 0, 0]), dim=1)
                beta = 2 * torch.sigmoid(z[:, 3] - 6.0)
                d = d - beta[:, None] * w * (w * d).sum(1, keepdim=True)
            out.append(d)
        return torch.stack(out, 1)


def err(m, D, bs=1000, stats=None):
    with torch.no_grad():
        dh = torch.cat([m(D['a'][i:i + bs], D['d0'][i:i + bs], stats) for i in range(0, len(D['d0']), bs)])
    return dh, ((dh - D['dev']) ** 2).mean(-1)                                    # [Q, H, 3], per (query, lead) MSE


def train(kind, seed, epochs, z, log):
    torch.manual_seed(seed)
    TR, VA = load('train', z), load('val', z)
    s_d = float(np.sqrt((z['train_d0'] ** 2).mean()))
    m = Op(kind, s_d)
    dh, _ = err(m, VA)
    gap = float((dh - VA['d0'][:, None]).abs().max())
    assert gap == 0.0 if kind != 'path' else gap <= 0.25 * float(VA['d0'].abs().max()), f'{kind} does not start at identity ({gap})'
    log(f'{kind} seed {seed}: max |dhat - delta0| at init {gap:.2e} (0 = exact identity; PaTH beta0 ~ 0.005 per step)')
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    v0 = float(err(m, VA)[1].mean())
    best, state, curve = v0, {k: t.clone() for k, t in m.state_dict().items()}, []
    for ep in range(epochs):
        t0, tl, nb = time.time(), 0.0, 0
        perm = torch.randperm(len(TR['d0']), generator=g)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            loss = ((m(TR['a'][b], TR['d0'][b]) - TR['dev'][b]) ** 2).mean()
            assert torch.isfinite(loss), f'{kind} non-finite loss'
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 10.0); opt.step()
            tl += loss.item(); nb += 1
        v = float(err(m, VA)[1].mean())
        curve.append((tl / nb, v))
        if v < best:
            best, state = v, {k: t.clone() for k, t in m.state_dict().items()}
        log(f'{kind} seed {seed} epoch {ep + 1}: train {tl / nb:.6f} val {v:.6f} (init {v0:.6f}) {time.time() - t0:.0f}s')
    m.load_state_dict(state)
    return m, best, v0, curve


def main():
    mode = sys.argv[1]
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
    if mode == 'prep':
        return prep()
    z = np.load(DATA)
    log = lambda s: print(s, flush=True)
    if mode == 'smoke':
        for kind in KINDS:
            m, best, v0, curve = train(kind, 0, 2, z, log)
            assert all(np.isfinite(c).all() for c in curve)
            log(f'SMOKE {kind}: params {sum(p.numel() for p in m.parameters())} best val {best:.6f} vs identity start {v0:.6f}')
        log('SMOKE OK (no test evaluation)')
    elif mode == 'run':
        kind, seed = sys.argv[2], int(sys.argv[3])
        m, best, v0, curve = train(kind, seed, 40, z, log)
        st = dict(K=0.0, S=0.0, n=0)
        dh, se = err(m, load('test', z), stats=st)
        np.savez(f'{OUT}/{kind}_s{seed}.npz', dh=dh.numpy(), curve=np.array(curve), best_val=best, init_val=v0,
                 params=sum(p.numel() for p in m.parameters()), K=st['K'] / max(st['n'], 1), S=st['S'] / max(st['n'], 1))
        log(f'{kind} seed {seed}: best val {best:.6f} (identity {v0:.6f}); saved')
    elif mode == 'report':
        report(z)


def report(z):
    dev = z['test_x'] - z['test_a'][:, 1:]                                         # float64 true deviation
    tid = z['test_tid']
    nt = int(tid.max()) + 1
    d0 = z['test_d0']
    P = {'retrieve': np.zeros_like(dev), 'identity': np.repeat(d0[:, None], H, 1), 'smap': z['test_smap'], 'tangent': z['test_tangent']}
    for k in KINDS:
        for s in SEEDS:
            P[f'{k}_s{s}'] = np.load(f'{OUT}/{k}_s{s}.npz')['dh'].astype(np.float64)
    se = {k: ((v - dev) ** 2).mean(-1) for k, v in P.items()}                    # [Q, H]
    ae = {k: np.abs(v - dev).mean(-1) for k, v in P.items()}
    mse = {k: float(v.mean()) for k, v in se.items()}
    ident, tan = mse['identity'], mse['tangent']
    tg = 1 - tan / ident
    print(f'test (4000 queries, 200 independent trajectories), H = {H}; tangent gain over identity {100 * tg:.1f}%')
    sc = json.load(open('pat347/p2/short_confirm.json'))
    assert abs(mse['tangent'] - sc['MSE']['mean']['P2']) < 1e-9 * max(1, tan) + 1e-12, 'tangent differs from the gate run'
    grow = np.linalg.norm(dev[:, -1], axis=1) > np.linalg.norm(d0, axis=1)
    rows = {}
    for k in P:
        tot = se[k].sum(1)
        top = np.sort(tot)[::-1][:40].sum() / tot.sum()
        nrm = np.linalg.norm(P[k], axis=-1); tn = np.linalg.norm(dev, axis=-1)
        cos = (P[k] * dev).sum(-1) / np.maximum(nrm * tn, 1e-30)
        rows[k] = dict(mse=mse[k], mae=float(ae[k].mean()), top1pct=float(top), gain=1 - mse[k] / ident, share=(1 - mse[k] / ident) / tg,
                       grow=float(se[k][grow].mean()), shrink=float(se[k][~grow].mean()),
                       cos_med=float(np.median(cos)) if k != 'retrieve' else float('nan'),
                       norm_ratio_med=float(np.median(nrm / np.maximum(tn, 1e-30))),
                       lead=[float(se[k][:, a:b].mean()) for a, b in ((0, 10), (10, 25), (25, 50))])
        if '_s' in k:
            f = np.load(f'{OUT}/{k}.npz')
            rows[k].update(params=int(f['params']), best_val=float(f['best_val']), K=float(f['K']), S=float(f['S']))
        r = rows[k]
        print(f'{k:14s} MSE {r["mse"]:.6f} MAE {r["mae"]:.5f} | gain vs identity {100 * r["gain"]:+.1f}% share of tangent gain '
              f'{r["share"]:.2f} | per-lead MSE h1-10/11-25/26-50 {[round(x, 6) for x in r["lead"]]} | top-1% queries {100 * r["top1pct"]:.1f}% '
              f'of SSE | growth {r["grow"]:.6f} shrink {r["shrink"]:.6f} | median cos {r["cos_med"]:.3f} norm ratio {r["norm_ratio_med"]:.3f}'
              + (f' | params {r["params"]} best val {r["best_val"]:.6f}' + (f' |K| {r["K"]:.3f} |S| {r["S"]:.3f}' if k.startswith('lie') else '')
                 if 'params' in r else ''))
    print(f'growth samples {grow.sum()} / shrink {(~grow).sum()}')
    print('\npaired bootstrap over trajectories, MSE ratio [95% CI]:')
    for k in ('path', 'lie'):
        for c in ('mlp', 'dyn_matrix', 'smap', 'identity', 'retrieve'):
            for s in SEEDS:
                cc = c if c in ('smap', 'identity', 'retrieve') else f'{c}_s{s}'
                r, ci = ratio_ci(se[f'{k}_s{s}'].sum(1), se[cc].sum(1), tid, nt)
                print(f'  {k}_s{s} / {cc}: {r:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]')
    dec = {}
    if tg <= 0:
        print('ENTRY CHECK FAILED: tangent gain over identity <= 0 -> recovery share undefined, stop')
    else:
        for k in ('path', 'lie'):
            rec = all(rows[f'{k}_s{s}']['share'] >= 0.5 for s in SEEDS)
            beat = all(rows[f'{k}_s{s}']['mse'] <= 0.97 * rows[c if c == 'smap' else f'{c}_s{s}']['mse']
                       for c in ('mlp', 'dyn_matrix', 'smap') for s in SEEDS)
            dec[k] = dict(recover50=rec, beats_controls_3pct=beat, passed=rec and beat)
            print(f'DECISION {k}: >= 50% of tangent gain in all seeds {rec}; <= 0.97 x mlp, dyn_matrix, S-map in all seeds {beat} -> '
                  f'{"PASS" if rec and beat else "FAIL"}')
        for k in ('mlp', 'dyn_matrix'):
            print(f'  {k}: beats retrieve in all seeds {all(rows[f"{k}_s{s}"]["mse"] < mse["retrieve"] for s in SEEDS)}, '
                  f'share of tangent gain {[round(rows[f"{k}_s{s}"]["share"], 2) for s in SEEDS]}')
    json.dump(dict(rows=rows, decision=dec, tangent_gain=tg), open(f'{OUT}/report.json', 'w'), indent=1)
    np.savez(f'{OUT}/test_errors.npz', **{f'se_{k}': v for k, v in se.items()}, **{f'ae_{k}': v for k, v in ae.items()}, tid=tid, grow=grow)


if __name__ == '__main__':
    main()

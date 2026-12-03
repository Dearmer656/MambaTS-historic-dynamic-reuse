"""PAT-347 Lorenz Task B (review b51299e3): does retrieval + deviation correction beat direct state prediction without retrieval?
Fixed before any number of this task was seen (2026-12-03):
  data: as p2_lorenz_learn.py (Lorenz-63, dt 0.01, bank = gate-1 library seed 1, N_lib 1e5, H 50, train seed 101 = 20000 queries,
     val seed 102 = 4000). NEW final test: seed 103, 200 independent trajectories x 20 queries, same bank. The seed-100 test was
     already seen: it is reported only as a diagnostic.
  direct arms (no bank at inference; x0 = a0 + delta0 is the query state; same normalisation (x - mean_bank) / std_bank):
     direct_mlp  xhat_h = x0 + std * f(x0n, h/H), f 4 -> 116 -> 116 -> 3 tanh (14,503 params ~ retrieval mlp 14,467)
     step_mlp    xhat_{h+1} = xhat_h + std * g(xhat_hn), xhat_0 = x0, g 3 -> 67 -> 67 -> 3 tanh (5,028 params ~ dyn/lie 5,001)
     last layers zero-initialised (start = persistence xhat_h = x0). Same recipe as the retrieval arms: loss MSE over h = 1..50,
     Adam 1e-3, batch 256, 40 epochs, grad clip 10, best-val epoch; seeds 0, 1, 2.
  data-access control: the direct arm with the lower mean best-val (query data) is retrained with the same queries PLUS every bank
     window (x0 = lib[i], x_h = lib[i + h], i < 1e5: 100,000 extra samples, 6x the data and compute), tag '<arm>_bank'.
  retrieval arms (mlp, dyn_matrix, path, lie) are retrained with the unchanged p2_lorenz_learn recipe to save checkpoints; the retrain
     uses the identical recipe and seeds (no re-tuning); the gap to the saved seed-100 predictions is logged (CPU float nondeterminism).
  decision (seed 103 test; selection uses val only):
     R* = retrieval arm with the lowest mean best-val in the earlier runs; D* = direct arm (query data) with the lowest mean best-val.
     retrieval correction has value beyond direct prediction iff MSE(R*, seed s) <= 0.97 x MSE(D*, seed s) for all three seeds;
     paired trajectory-bootstrap CI reported. Same comparison vs D*_bank reported (secondary, discloses the extra data).
     If R* is not reliably better, full-state Lorenz retrieve + transport stops being a main contribution.
usage: python -m pat347.p2_direct prep | run ARM SEED | report"""
import json
import os
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(__file__))
import p2_lorenz_learn as L  # noqa: E402
from p2_common import N_LIB, library, nearest, queries, ratio_ci, tangent  # noqa: E402

H, OUT = L.H, 'pat347/p2/direct'
T2 = f'{OUT}/test103.npz'
RETR, DIRECT = ('mlp', 'dyn_matrix', 'path', 'lie'), ('direct_mlp', 'step_mlp')


def smap(lib, j, d0, k=20):
    cand = lib[:N_LIB]
    nb = np.empty((len(j), k), dtype=np.int64)
    for i in range(0, len(j), 200):
        dd = ((cand[j[i:i + 200]][:, None] - cand[None]) ** 2).sum(-1)
        dd[np.abs(np.arange(N_LIB)[None] - j[i:i + 200, None]) < 200] = np.inf
        nb[i:i + 200] = np.argpartition(dd, k, axis=1)[:, :k]
    dX = cand[nb] - cand[j][:, None]
    A = dX.transpose(0, 2, 1) @ dX + 1e-6 * np.eye(3)
    out = np.empty((len(j), H, 3))
    for h in range(1, H + 1):
        dY = lib[nb + h] - lib[j + h][:, None]
        M = np.linalg.solve(A, dX.transpose(0, 2, 1) @ dY).transpose(0, 2, 1)
        out[:, h - 1] = (M @ d0[..., None])[..., 0]
    return out


def prep():
    os.makedirs(OUT, exist_ok=True)
    z = np.load(L.DATA)
    lib = library(N_LIB, 200)
    # reference recomputation must equal the learning-stage data (seed 100)
    assert np.allclose(smap(lib, z['test_j'], z['test_d0']), z['test_smap'], rtol=0, atol=1e-10), 'S-map recompute differs'
    X0, Xh, tid = queries(103, 200, H)
    j = nearest(X0, lib[:N_LIB])
    a = np.stack([lib[j + h] for h in range(H + 1)], 1)
    d0 = X0 - a[:, 0]
    Jd, _ = tangent(a[:, 0], d0, H, ah=a[:, 1:])
    np.savez(T2, a=a, d0=d0, x=Xh, x0=X0, tid=tid, j=j, tangent=Jd, smap=smap(lib, j, d0))
    print(f'seed 103 test: {len(X0)} queries, median |delta0| {np.median(np.linalg.norm(d0, axis=1)):.4f}; saved {T2}')


class Direct(nn.Module):
    def __init__(self, kind, mu, sd):
        super().__init__()
        self.kind = kind
        self.register_buffer('mu', torch.tensor(mu, dtype=torch.float32)); self.register_buffer('sd', torch.tensor(sd, dtype=torch.float32))
        w = 116 if kind == 'direct_mlp' else 67
        self.net = nn.Sequential(nn.Linear(4 if kind == 'direct_mlp' else 3, w), nn.Tanh(), nn.Linear(w, w), nn.Tanh(), nn.Linear(w, 3))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x0):
        B = len(x0)
        if self.kind == 'direct_mlp':
            hh = torch.arange(1, H + 1, dtype=x0.dtype)[None, :, None].expand(B, H, 1) / H
            inp = torch.cat([((x0 - self.mu) / self.sd)[:, None].expand(B, H, 3), hh], -1)
            return x0[:, None] + self.sd * self.net(inp)
        x, out = x0, []
        for _ in range(H):
            x = x + self.sd * self.net((x - self.mu) / self.sd)
            out.append(x)
        return torch.stack(out, 1)


def direct_data(z, sp, bank=False):
    x0 = z[f'{sp}_a'][:, 0] + z[f'{sp}_d0']
    x = z[f'{sp}_x']
    if bank:
        lib = library(N_LIB, 200)
        x0 = np.concatenate([x0, lib[:N_LIB]])
        x = np.concatenate([x, np.stack([lib[1 + h:N_LIB + 1 + h] for h in range(H)], 1)])
    return dict(x0=torch.tensor(x0, dtype=torch.float32), x=torch.tensor(x, dtype=torch.float32))


def pred(m, x0, bs=2000):
    with torch.no_grad():
        return torch.cat([m(x0[i:i + bs]) for i in range(0, len(x0), bs)])


def train_direct(kind, seed, bank, z, log):
    """same loop as p2_lorenz_learn.train: Adam 1e-3, batch 256, 40 epochs, clip 10, best val, generator seeded by seed."""
    torch.manual_seed(seed)
    TR, VA = direct_data(z, 'train', bank), direct_data(z, 'val')
    m = Direct(kind, z['mu'], z['sd'])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    v0 = float(((pred(m, VA['x0']) - VA['x']) ** 2).mean())
    best, state, curve = v0, {k: t.clone() for k, t in m.state_dict().items()}, []
    for ep in range(40):
        perm = torch.randperm(len(TR['x0']), generator=g)
        tl, nb = 0.0, 0
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            loss = ((m(TR['x0'][b]) - TR['x'][b]) ** 2).mean()
            assert torch.isfinite(loss)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 10.0); opt.step()
            tl += loss.item(); nb += 1
        v = float(((pred(m, VA['x0']) - VA['x']) ** 2).mean())
        curve.append((tl / nb, v))
        if v < best:
            best, state = v, {k: t.clone() for k, t in m.state_dict().items()}
        log(f'{kind}{"_bank" if bank else ""} seed {seed} epoch {ep + 1}: train {tl / nb:.6f} val {v:.6f} (init {v0:.6f}) n_train {len(TR["x0"])}')
    m.load_state_dict(state)
    return m, best, curve


def run(arm, seed):
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
    z, t2 = np.load(L.DATA), np.load(T2)
    log = lambda s: print(s, flush=True)
    if arm in RETR:
        m, best, v0, curve = L.train(arm, seed, 40, z, log)
        old = np.load(f'{L.OUT}/{arm}_s{seed}.npz')
        dh100, _ = L.err(m, L.load('test', z))
        gap = float(np.abs(dh100.numpy() - old['dh']).max())
        mse_new, mse_old = float(((dh100.numpy() - L.load('test', z)['dev'].numpy()) ** 2).mean()), float(((old['dh'] - L.load('test', z)['dev'].numpy()) ** 2).mean())
        log(f'{arm} seed {seed}: retrain vs saved run: max |dhat diff| {gap:.2e}, best val {best:.6f} vs {float(old["best_val"]):.6f}, '
            f'seed-100 test MSE {mse_new:.6f} vs {mse_old:.6f} (same recipe, not re-tuned)')
        T = dict(a=torch.tensor((t2['a'] - z['mu']) / z['sd'], dtype=torch.float32), d0=torch.tensor(t2['d0'], dtype=torch.float32),
                 dev=torch.tensor(t2['x'] - t2['a'][:, 1:], dtype=torch.float32))
        dh = L.err(m, T)[0].numpy().astype(np.float64)
        xhat = t2['a'][:, 1:] + dh
        dhv = L.err(m, L.load('val', z))[0].numpy()
        xval = z['val_a'][:, 1:] + dhv
    else:
        bank = arm.endswith('_bank')
        kind = arm[:-5] if bank else arm
        m, best, curve = train_direct(kind, seed, bank, z, log)
        xhat = pred(m, torch.tensor(t2['x0'], dtype=torch.float32)).numpy().astype(np.float64)
        xval = pred(m, direct_data(z, 'val')['x0']).numpy()
        x100 = pred(m, direct_data(z, 'test')['x0']).numpy()
        np.save(f'{OUT}/{arm}_s{seed}_test100.npy', x100)
    torch.save(m.state_dict(), f'{OUT}/{arm}_s{seed}.pt')
    np.savez(f'{OUT}/{arm}_s{seed}.npz', xhat=xhat, xval=xval, best_val=best, curve=np.array(curve), repro_gap=gap if arm in RETR else -1.0,
             params=sum(p.numel() for p in m.parameters() if p.requires_grad))
    log(f'{arm} seed {seed}: saved; seed-103 test MSE {((xhat - t2["x"]) ** 2).mean():.6f}')


def report():
    z, t2 = np.load(L.DATA), np.load(T2)
    x, tid = t2['x'], t2['tid']
    P = {'retrieve': t2['a'][:, 1:], 'identity': t2['a'][:, 1:] + t2['d0'][:, None], 'smap': t2['a'][:, 1:] + t2['smap'],
         'tangent': t2['a'][:, 1:] + t2['tangent']}
    bv = {}
    arms = list(RETR) + list(DIRECT) + [a for a in (f'{d}_bank' for d in DIRECT) if os.path.exists(f'{OUT}/{a}_s0.npz')]
    for a in arms:
        for s in range(3):
            f = np.load(f'{OUT}/{a}_s{s}.npz')
            P[f'{a}_s{s}'] = f['xhat']; bv.setdefault(a, []).append(float(f['best_val']))
    se = {k: ((v - x) ** 2).mean(-1) for k, v in P.items()}
    ae = {k: np.abs(v - x).mean(-1) for k, v in P.items()}
    vx = z['val_x']
    print('mean best-val (selection) ' + ' | '.join(f'{a} {np.mean(v):.6f}' for a, v in bv.items()))
    print(f'\nseed-103 test ({len(x)} queries, 200 new trajectories), H {H}:')
    for k in P:
        t = np.sort(se[k].sum(1))[::-1]
        vmse = ''
        if '_s' in k:
            vmse = f' | val MSE {((np.load(f"{OUT}/{k}.npz")["xval"] - vx) ** 2).mean():.6f}'
        print(f'  {k:18s} MSE {se[k].mean():.6f} MAE {ae[k].mean():.5f} | per-lead h1-10/11-25/26-50 '
              f'{[round(float(se[k][:, a:b].mean()), 6) for a, b in ((0, 10), (10, 25), (25, 50))]} | top-1% share {100 * t[:40].sum() / t.sum():.1f}%{vmse}')
    old_bv = {a: np.mean([float(np.load(f'{L.OUT}/{a}_s{s}.npz')['best_val']) for s in range(3)]) for a in RETR}
    Rs = min(RETR, key=lambda a: old_bv[a])                                   # selection from the earlier runs (pre-registered)
    print('earlier-run mean best-val ' + ' | '.join(f'{a} {v:.6f}' for a, v in old_bv.items()))
    Ds = min(DIRECT, key=lambda a: np.mean(bv[a]))
    print(f'\nR* (lowest mean best-val, retrieval) = {Rs}; D* (lowest mean best-val, direct, query data) = {Ds}')
    dec = {}
    for D in (Ds, f'{Ds}_bank'):
        if f'{D}_s0' not in se:
            continue
        rows = []
        for s in range(3):
            r, ci = ratio_ci(se[f'{Rs}_s{s}'].sum(1), se[f'{D}_s{s}'].sum(1), tid, 200)
            rows.append((r, ci))
            print(f'  {Rs}_s{s} / {D}_s{s}: MSE ratio {r:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]')
        ok = all(r <= 0.97 for r, _ in rows)
        dec[D] = dict(ratios=[r for r, _ in rows], cis=[ci.tolist() for _, ci in rows], passed=bool(ok))
        print(f'DECISION ({"primary" if D == Ds else "secondary, extra bank data"}) {Rs} <= 0.97 x {D} in all seeds: {ok}')
    json.dump(dict(mse={k: float(v.mean()) for k, v in se.items()}, mae={k: float(v.mean()) for k, v in ae.items()}, best_val=bv,
                   R=Rs, D=Ds, decision=dec), open(f'{OUT}/report.json', 'w'), indent=1)
    np.savez(f'{OUT}/test103_errors.npz', **{f'se_{k}': v for k, v in se.items()}, tid=tid)


if __name__ == '__main__':
    {'prep': prep, 'run': lambda: run(sys.argv[2], int(sys.argv[3])), 'report': report}[sys.argv[1]]()

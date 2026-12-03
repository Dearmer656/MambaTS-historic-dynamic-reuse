"""PAT-347 real-world candidate-level deviation transport: train / evaluate one arm (task 021a089f, review 46befb07).
Fixed before any result of this stage was seen (2026-12-03):
  data: Weather / ETTm1 / Traffic, L = H = 96, PAT-347 splits, origins (train stride 1, Traffic 4 as the PAT-347 caches), frozen
     FreshCast RKR pat347/fc/fc_H96.pt (sha256 prefix logged), 216 candidates, metadata rebuilt in memory (pat347/ct_data.py).
  recipe (every trained arm): Adam lr 1e-3, batch 32 origins x all channels (micro-batches, gradient accumulation weighted by size),
     grad-norm clip 10, at most 10 epochs, early stopping patience 3 on validation MSE, best-val checkpoint; seeds 0, 1, 2.
     Loss = MSE of the prediction in standardised data units (prediction = mu_q + sd_q * yhat_n).
  test outputs per (origin, channel) query: MSE, MAE, per-patch SSE (steps 1-32, 33-64, 65-96), g = (|e|^2 - |e - c|^2) / H with
     e = Y - r, c = prediction - r; effective correctable weight w = sum pi m; checkpoint; seed 0 (not Traffic) test predictions fp16.
     Candidate arms also: pi*m-weighted cosine and norm ratio of dhat_{j,k} vs the true candidate deviation Y_k - a_{j,k}, and the
     pi*m-weighted share of candidates whose true deviation grows (|Y_3 - a_3| > |delta_0|) (diagnostics only).
  RECIPE CHANGE 2026-12-03 (user-approved plan A, decided on the Weather smoke + pat347/ct_diag.py, train/val only, no test seen):
     Adam lr 1e-4 (was 1e-3), grad-norm clip 1 (was 10), network inputs clipped to +-10 (ct_model.INCLIP), and the best-val choice
     also considers the initial state (epoch 0) and the no-correction state (prediction = r; not for 'direct'); the selected state
     ('off' / 'init' / epoch k) is saved. Reason: smoke diverged (dyn train loss 542; Weather has 10% near-constant query windows at
     the 0.01 sd floor, normalised candidate values up to ~800) and the identity start is worse than r on 62-92% of queries.
  implementation gate (run every time): arm 'zero' reproduces r elementwise; r from the metadata equals the PAT-347 cache test_r.
usage: python -m pat347.ct_train DATASET ARM SEED [smoke]"""
import os
import sys
import time

import numpy as np
import torch

from pat347 import ct_data as cd
from pat347 import fc_official as fc
from pat347.ct_model import CT

H, BS_ORIG, LR, EPOCHS, PATIENCE, CLIP = 96, 32, 1e-4, 10, 3, 1.0
MB = {'traffic': 256}                                                           # queries per micro-batch (memory)


def run_batch(S, net, M, idx, pt, dev, need=False):
    t, c = M['t'][idx].to(dev), M['c'][idx].to(dev)
    s, pi, m = M['s'][idx].to(dev).long(), M['pi'][idx].to(dev), M['m'][idx].to(dev)
    A = cd.arrays(S, t, c, s, H, pt)
    o = net(A['Xn'], A['Rn'], A['Vn'], pi, m, need_dhat=True) if need else net(A['Xn'], A['Rn'], A['Vn'], pi, m)
    yn, dh = o if need and isinstance(o, tuple) else (o, None)
    pred = A['mq'][:, None] + A['sq'][:, None] * yn
    return pred, A, pi, m, dh


@torch.no_grad()
def evaluate(S, net, M, pt, dev, mb, full=False):
    net.eval()
    n = len(M['t'])
    res = {k: [] for k in ('mse', 'mae', 'g', 'psse', 'pred')}
    diag = np.zeros(5)                                                           # sum w cos, sum w ratio, sum w (over patches); sum pi m grow, sum pi m
    for i in range(0, n, mb):
        idx = torch.arange(i, min(n, i + mb))
        pred, A, pi, m, dh = run_batch(S, net, M, idx, pt, dev, need=full and net.arm not in ('zero', 'direct', 'avg_full', 'agg_mlp'))
        Y = A['Y']
        r = A['mq'][:, None] + A['sq'][:, None] * (pi[..., None] * A['Vn']).sum(1)
        e, cc = Y - r, pred - r
        res['mse'].append(((pred - Y) ** 2).mean(1).cpu()); res['mae'].append((pred - Y).abs().mean(1).cpu())
        res['g'].append(((e ** 2).sum(1) - ((e - cc) ** 2).sum(1)).cpu() / H)
        res['psse'].append(((pred - Y) ** 2).view(-1, 3, 32).sum(-1).cpu())
        if full:
            res['pred'].append(pred.half().cpu())
        if dh is not None:
            B, NC = pi.shape
            a = A['Vn'].reshape(B, NC, 3, 32)
            tru = ((Y - A['mq'][:, None]) / A['sq'][:, None]).reshape(B, 1, 3, 32) - a       # true candidate deviation
            d0 = (A['Xn'][:, -32:])[:, None] - A['Rn'][..., -32:]
            w = (pi * m)[..., None].expand(-1, -1, 3)
            nt, nd = tru.norm(dim=-1), dh.norm(dim=-1)
            ok = (nt > 1e-8) & (nd > 1e-8)
            cos = torch.where(ok, (tru * dh).sum(-1) / (nt * nd).clamp_min(1e-12), torch.zeros_like(nt))
            wv = w * ok
            diag += [float((wv * cos).sum()), float((wv * nd / nt.clamp_min(1e-8)).sum()),
                     float(wv.sum()), float(((pi * m) * (nt[..., 2] > d0.norm(dim=-1))).sum()), float((pi * m).sum())]
    out = {k: torch.cat(v).numpy() for k, v in res.items() if v}
    if diag[2] > 0:
        out['cand_cos'], out['cand_ratio'], out['cand_grow'] = diag[0] / diag[2], diag[1] / diag[2], diag[3] / diag[4]
    return out


def main(ds, arm, seed, smoke=False):
    dev = 'cuda'
    torch.manual_seed(seed); np.random.seed(seed)
    out = f'pat347/ct/{ds}'
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    S = fc.Series(ds, './dataset', dev)
    rkr, sha = cd.load_rkr(H, dev)
    pt = cd.ptype(S, dev)
    stride = 4 if ds == 'traffic' else 1
    O = {sp: cd.origins(S, sp, H, stride if sp == 'train' else 1) for sp in ('train', 'val', 'test')}
    if smoke:
        O = {'train': O['train'][:3000], 'val': O['val'][:500], 'test': O['test'][:300]}
    M = {sp: cd.meta_split(S, rkr, o, H) for sp, o in O.items()}
    print(f'{ds} {arm} seed {seed} | RKR sha {sha} | origins ' + ' '.join(f'{k} {len(v)}' for k, v in O.items()) +
          f' x C {S.C} | metadata {time.time() - t0:.0f}s', flush=True)
    for sp, Mm in M.items():
        w = (Mm['pi'] * Mm['m']).sum(1)
        print(f'  {sp}: correctable weight sum pi m mean {w.mean():.3f} q10/50/90 {np.round(np.quantile(w.numpy(), [.1, .5, .9]), 3).tolist()} | '
              f'correctable candidates per query {Mm["m"].float().sum(1).mean():.1f} / {cd.NC}', flush=True)
    mb = MB.get(ds, 512) if arm not in ('dyn', 'lie') else MB.get(ds, 512) // 2
    # implementation gate: zero arm == r == PAT-347 cache r (first 40 test origins)
    z = CT('zero').to(dev)
    n0 = min(40, len(O['test'])) * S.C
    old = np.load(f'pat347/top1/{ds}_top1.npz')
    assert np.array_equal(old['test_t'][:len(O['test'])], O['test'].numpy()), 'test origins differ from the PAT-347 cache'
    r_old_all = torch.tensor(old['test_r'][:n0 // S.C].reshape(-1, H))
    gate = [0.0, 0.0, 0.0]
    with torch.no_grad():
        for i in range(0, n0, mb):
            idx = torch.arange(i, min(n0, i + mb))
            pred, A, pi, m, _ = run_batch(S, z, M['test'], idx, pt, dev)
            r = (pi[..., None] * (A['mq'][:, None, None] + A['sq'][:, None, None] * A['Vn'])).sum(1)
            r_fc = fc.memory_forecast(S, rkr, M['test']['t'][idx].to(dev), M['test']['c'][idx].to(dev), H)
            for gi, v in enumerate(((pred - r).abs().max(), (r - r_fc).abs().max(), (r - r_old_all[idx].to(dev)).abs().max())):
                gate[gi] = max(gate[gi], float(v))
    print(f'  gate: max|zero - r| {gate[0]:.2e} max|r - fc.memory_forecast| {gate[1]:.2e} max|r - cache test_r| {gate[2]:.2e}', flush=True)
    assert gate[0] < 1e-4 and gate[1] < 1e-4 and gate[2] < 1e-4, 'implementation gate failed'
    del old
    net = CT(arm).to(dev)
    npar = sum(p.numel() for p in net.parameters())
    curve, best, tt0 = [], float('inf'), time.time()
    torch.cuda.reset_peak_memory_stats()
    if npar > 0:
        opt = torch.optim.Adam(net.parameters(), lr=LR)
        g = torch.Generator().manual_seed(seed)
        no, C = len(O['train']), S.C
        bad = 0
        v0 = float(evaluate(S, net, M['val'], pt, dev, mb)['mse'].mean())
        best, best_state, chosen = v0, {k: x.detach().clone() for k, x in net.state_dict().items()}, 'init'
        if arm != 'direct':
            net.off.fill_(True)
            voff = float(evaluate(S, net, M['val'], pt, dev, mb)['mse'].mean())
            net.off.fill_(False)
            if voff < best:
                best, chosen = voff, 'off'
                best_state = {k: x.detach().clone() for k, x in net.state_dict().items()}; best_state['off'] = torch.tensor(True, device=dev)
        print(f'  params {npar} | val MSE at init {v0:.5f} | no-correction (r) {voff if arm != "direct" else float("nan"):.5f}', flush=True)
        for ep in range(1 if smoke else EPOCHS):
            net.train()
            perm = torch.randperm(no, generator=g)
            tl, nq = 0.0, 0
            for i in range(0, no, BS_ORIG):
                q = (perm[i:i + BS_ORIG][:, None] * C + torch.arange(C)[None]).reshape(-1)
                opt.zero_grad()
                for j in range(0, len(q), mb):
                    qq = q[j:j + mb]
                    pred, A, _, _, _ = run_batch(S, net, M['train'], qq, pt, dev)
                    loss = ((pred - A['Y']) ** 2).mean()
                    assert torch.isfinite(loss), 'non-finite loss'
                    (loss * len(qq) / len(q)).backward()
                    tl += float(loss) * len(qq); nq += len(qq)
                torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
                opt.step()
            v = float(evaluate(S, net, M['val'], pt, dev, mb)['mse'].mean())
            curve.append((tl / nq, v))
            print(f'  epoch {ep + 1}: train {tl / nq:.5f} val {v:.5f} ({time.time() - tt0:.0f}s, peak mem {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)', flush=True)
            if v < best:
                best, bad, chosen = v, 0, f'epoch{ep + 1}'
                best_state = {k: x.detach().clone() for k, x in net.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    print('  early stopping', flush=True); break
        net.load_state_dict(best_state)
        print(f'  selected state: {chosen} (val {best:.5f})', flush=True)
    else:
        chosen = 'none'
        best = float(evaluate(S, net, M['val'], pt, dev, mb)['mse'].mean())
    train_s = time.time() - tt0
    if smoke:
        print(f'SMOKE {ds} {arm}: selected {chosen} | params {npar} best val {best:.5f} train {train_s:.0f}s peak mem {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB')
        return
    ti = time.time()
    res = evaluate(S, net, M['test'], pt, dev, mb, full=True)
    inf_s = time.time() - ti
    keep_pred = seed == 0 and ds != 'traffic'
    w = (M['test']['pi'] * M['test']['m']).sum(1).numpy()
    np.savez(f'{out}/{arm}_s{seed}.npz', mse=res['mse'], mae=res['mae'], g=res['g'], psse=res['psse'], w=w,
             **({'pred': res['pred']} if keep_pred else {}), curve=np.array(curve), best_val=best, params=npar, train_s=train_s,
             infer_s=inf_s, chosen=chosen, peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30, test_t=O['test'].numpy(), C=S.C, rkr_sha=sha,
             **{k: res[k] for k in ('cand_cos', 'cand_ratio', 'cand_grow') if k in res})
    torch.save(net.state_dict(), f'{out}/{arm}_s{seed}.pt')
    print(f'TEST {ds} {arm} seed {seed}: MSE {res["mse"].mean():.5f} MAE {res["mae"].mean():.5f} | mean g {res["g"].mean():+.5f} | '
          f'best val {best:.5f} ({chosen}) | params {npar} | train {train_s:.0f}s infer {inf_s:.0f}s' +
          (f' | cand cos {res["cand_cos"]:.3f} ratio {res["cand_ratio"]:.3f} grow {res["cand_grow"]:.3f}' if 'cand_cos' in res else ''), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), len(sys.argv) > 4 and sys.argv[4] == 'smoke')

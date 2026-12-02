"""PAT-347 P0: residual diagnosis of the existing direction-1 checkpoints (no training). Plan: Linear comment 2ea27f7e (2026-12-02).
Per lead h, on the final (global-standardized) scale, with r = FreshCast r, yhat = model, Y = truth:
  e_h = Y_h - r_h, c_h = yhat_h - r_h,  Delta_h = E[e_h^2] - E[(e_h - c_h)^2] = 2 E[e_h c_h] - E[c_h^2]   (exact).
Sums over origins x channels are saved per lead for train / val / test (train = cached training origins, Traffic stride 4, Electricity 2).
kappa = sum e c / sum c^2 (Delta > 0 iff kappa > 1/2; kappa = 1 means calibrated magnitude).
Shrinkage: one lambda per (dataset, H, arm), fitted on val only, lambda* = clip_[0,1](sum_val e c / (sum_val c^2 + eps)); test yhat_shrink = r + lambda* c.
Saves pat347/p0/{dataset}_H{H}_{tag}.npz: per-split per-lead sums (ee, cc, ec, n) and test per-origin MSE of r, yhat, shrink.
Check: test per-origin MSE of yhat reproduces the saved training-time result.
usage: python -m pat347.p0_decomp DATASET [DATASET ...]"""
import os
import sys

import numpy as np
import torch

from pat347.top1_model import Top1
from pat347.top1_train import load

OUT96 = {'ETTm1': 'out', 'weather': 'out_weather', 'traffic': 'out_traffic', 'ETTh2': 'out_ETTh2', 'ETTm2': 'out_ETTm2',
         'electricity': 'out_electricity'}
TAGS = ['r_full_rope', 'r_full_path', 'rx_full_rope', 'r_vonly_rope']


@torch.no_grad()
def sweep(model, g, rkey, bs, lam=None):                                     # rkey 'V': both variants r and rx have V = FreshCast r
    """per-lead sums over origins x channels; per-origin MSE of r, yhat (and shrink if lam is given)."""
    H = g['Y'].shape[2]
    s = {k: torch.zeros(H, dtype=torch.float64, device='cuda') for k in ('ee', 'cc', 'ec')}
    po = {k: [] for k in ('r', 'model', 'shrink')}
    n = 0
    for i in range(0, len(g['Y']), bs):
        D, V, X, Y = (g[k][i:i + bs].to('cuda') for k in ('D', 'V', 'X', 'Y'))
        r = g[rkey][i:i + bs].to('cuda')
        yh = model(D, V, X)
        e, c = (Y - r).double(), (yh - r).double()
        s['ee'] += (e * e).sum((0, 1)); s['cc'] += (c * c).sum((0, 1)); s['ec'] += (e * c).sum((0, 1))
        n += e.shape[0] * e.shape[1]
        po['r'].append((e * e).mean((1, 2)).cpu()); po['model'].append(((e - c) ** 2).mean((1, 2)).cpu())
        if lam is not None:
            po['shrink'].append(((e - lam * c) ** 2).mean((1, 2)).cpu())
    out = {k: v.cpu().numpy() for k, v in s.items()}
    out['n'] = n
    out.update({f'po_{k}': torch.cat(v).numpy() for k, v in po.items() if v})
    return out


os.makedirs('pat347/p0', exist_ok=True)
for ds in sys.argv[1:]:
    for H in (96, 336):
        suf = '' if H == 96 else f'_H{H}'
        npz = f'pat347/top1/{ds}_top1{suf}.npz'
        run = f'pat347/top1/{OUT96[ds]}' if H == 96 else f'pat347/top1/out_{ds}{suf}'
        for tag in TAGS:
            if not os.path.exists(f'{run}/ckpt_{tag}/checkpoint.pth'):
                print(ds, H, tag, 'not trained, skipped'); continue
            variant, arm, pos = tag.split('_')
            model = Top1(arm, pos, resid=True).cuda().eval()
            model.load_state_dict(torch.load(f'{run}/ckpt_{tag}/checkpoint.pth', map_location='cuda'))
            res = {}
            for split in ('val', 'train', 'test'):
                g = load(npz, split, 'cuda', variant)
                bs = max(1, 1792 // g['Y'].shape[1] // (1 if H == 96 else 4))
                lam = res.get('lam') if split == 'test' else None
                o = sweep(model, g, 'V', bs, lam)
                for k, v in o.items():
                    res[f'{split}_{k}'] = v
                if split == 'val':
                    res['lam'] = float(np.clip(o['ec'].sum() / (o['cc'].sum() + 1e-12), 0.0, 1.0))
                del g
                torch.cuda.empty_cache()
            old = np.load(f'{run}/{tag}.npz')
            assert np.allclose(res['test_po_model'], old['model'], rtol=1e-3, atol=1e-6), tag
            assert np.allclose(res['test_po_r'], old['r'], rtol=1e-4, atol=1e-7), tag
            np.savez(f'pat347/p0/{ds}_H{H}_{tag}.npz', **res)
            k = {sp: res[f'{sp}_ec'].sum() / res[f'{sp}_cc'].sum() for sp in ('train', 'val', 'test')}
            print(f'{ds} H{H} {tag}: kappa train {k["train"]:.3f} val {k["val"]:.3f} test {k["test"]:.3f} | lam* {res["lam"]:.3f} | '
                  f'test MSE r {res["test_po_r"].mean():.5f} model {res["test_po_model"].mean():.5f} shrink {res["test_po_shrink"].mean():.5f}',
                  flush=True)
print('done')

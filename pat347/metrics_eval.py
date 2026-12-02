"""PAT-347: per-(origin, channel) test MSE and MAE of FreshCast r, V and the direction-1 checkpoints (no training), H96 and H336.
Saves pat347/top1/metrics/{dataset}_H{H}.npz with mse_{tag}, mae_{tag} [N_test, C] (mean over the H steps) and t (test origins).
The per-origin MSE is checked against the saved training-time result. usage: python -m pat347.metrics_eval [DATASET ...]"""
import os
import sys

import numpy as np
import torch

from pat347.top1_model import Top1
from pat347.top1_train import load

OUT96 = {'ETTm1': 'out', 'weather': 'out_weather', 'traffic': 'out_traffic', 'ETTh2': 'out_ETTh2', 'ETTm2': 'out_ETTm2',
         'electricity': 'out_electricity'}
TAGS = ['r_vonly_rope', 'rx_full_rope', 'r_full_rope', 'r_full_path']


@torch.no_grad()
def per_cell(model, g, bs):
    se, ae = [], []
    for i in range(0, len(g['Y']), bs):
        p = model(*(g[k][i:i + bs].to('cuda') for k in ('D', 'V', 'X')))
        e = p - g['Y'][i:i + bs].to('cuda')
        se.append((e ** 2).mean(2).cpu()); ae.append(e.abs().mean(2).cpu())
    return torch.cat(se).numpy(), torch.cat(ae).numpy()


os.makedirs('pat347/top1/metrics', exist_ok=True)
for ds in sys.argv[1:] or list(OUT96):
    for H in (96, 336):
        suf = '' if H == 96 else f'_H{H}'
        npz = f'pat347/top1/{ds}_top1{suf}.npz'
        run = f'pat347/top1/{OUT96[ds]}' if H == 96 else f'pat347/top1/out_{ds}{suf}'
        z = np.load(npz)
        Y = z['test_Y']
        res = {'t': z['test_t']}
        for k in ('r', 'V'):
            res[f'mse_{k}'] = ((z[f'test_{k}'] - Y) ** 2).mean(2); res[f'mae_{k}'] = np.abs(z[f'test_{k}'] - Y).mean(2)
        del z, Y
        for tag in TAGS:
            if not os.path.exists(f'{run}/{tag}.npz'):
                print(ds, H, tag, 'missing'); continue
            variant, arm, pos = tag.split('_')
            g = load(npz, 'test', 'cuda', variant)
            model = Top1(arm, pos, resid=True).cuda().eval()
            model.load_state_dict(torch.load(f'{run}/ckpt_{tag}/checkpoint.pth', map_location='cuda'))
            se, ae = per_cell(model, g, max(1, 1792 // g['Y'].shape[1] // (1 if H == 96 else 4)))
            old = np.load(f'{run}/{tag}.npz')
            assert np.allclose(se.mean(1), old['model'], rtol=1e-3, atol=1e-6), (tag, se.mean(), old['model'].mean())
            assert np.allclose(res['mse_r'].mean(1), old['r'], rtol=1e-4, atol=1e-7), tag
            res[f'mse_{tag}'], res[f'mae_{tag}'] = se, ae
            print(ds, H, tag, f'mse {se.mean():.5f} mae {ae.mean():.5f} | r mse {res["mse_r"].mean():.5f} mae {res["mae_r"].mean():.5f}', flush=True)
            del g, model
            torch.cuda.empty_cache()
        np.savez(f'pat347/top1/metrics/{ds}_H{H}.npz', **res)
print('done')

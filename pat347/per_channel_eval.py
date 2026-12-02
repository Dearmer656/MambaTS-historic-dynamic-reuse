"""PAT-347: per-channel test MSE of the trained direction-1 checkpoints (no training) -> per-channel gain vs FreshCast r.
For each dataset and tag: ckpt OUT/ckpt_{tag}/checkpoint.pth (best val), test split of the cache; saves
pat347/top1/perch/{dataset}.npz with mse_{tag} [N_test, C] (mean over 96 steps) and mse_r, mse_V.
usage: python -m pat347.per_channel_eval"""
import os

import numpy as np
import torch

from pat347.top1_model import Top1
from pat347.top1_train import load

RUNS = {'ETTm1': 'pat347/top1/out', 'weather': 'pat347/top1/out_weather', 'traffic': 'pat347/top1/out_traffic'}
TAGS = ['r_full_rope', 'r_full_path', 'r_full_lie', 'rx_full_rope', 'r_vonly_rope']


@torch.no_grad()
def per_cell(model, g, bs):
    dev = 'cuda'
    out = [((model(*(a[i:i + bs].to(dev) for a in (g['D'], g['V'], g['X']))) - g['Y'][i:i + bs].to(dev)) ** 2).mean(2).cpu()
           for i in range(0, len(g['Y']), bs)]
    return torch.cat(out).numpy()


os.makedirs('pat347/top1/perch', exist_ok=True)
for ds, run in RUNS.items():
    npz = f'pat347/top1/{ds}_top1.npz'
    res = {}
    for tag in TAGS:
        variant, arm, pos = tag.split('_')
        g = load(npz, 'test', 'cuda', variant)
        model = Top1(arm, pos, resid=True).cuda().eval()
        model.load_state_dict(torch.load(f'{run}/ckpt_{tag}/checkpoint.pth', map_location='cuda'))
        m = per_cell(model, g, max(1, 1792 // g['Y'].shape[1]))
        old = np.load(f'{run}/{tag}.npz')['model']                       # consistency with the saved per-origin result
        assert np.allclose(m.mean(1), old, rtol=1e-3, atol=1e-6), (tag, m.mean(), old.mean())
        res[f'mse_{tag}'] = m
        if 'mse_r' not in res:
            z = np.load(npz)
            Y = z['test_Y']
            res['mse_r'] = ((z['test_r'] - Y) ** 2).mean(2)
            res['mse_V'] = ((z['test_V'] - Y) ** 2).mean(2)
        print(ds, tag, f'{m.mean():.5f}', 'r', f'{res["mse_r"].mean():.5f}', flush=True)
        del g, model
        torch.cuda.empty_cache()
    np.savez(f'pat347/top1/perch/{ds}.npz', **res)
print('done')

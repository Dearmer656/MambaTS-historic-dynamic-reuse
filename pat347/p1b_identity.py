"""PAT-347 P1b: A_t = I intervention on trained PaTH / Lie checkpoints (no retraining). PaTH: beta_t = 0; Lie: G_t = 0.
Reports test MSE with and without the intervention, and how much the prediction moves: rms(yhat_I - yhat) / rms(yhat - r).
Reading (plan 2ea27f7e): prediction ~unchanged -> transport has little effect; prediction changes but loss not -> no net gain;
loss worse -> the trained model depends on it (not a substitute for a matched retrained control).
usage: python -m pat347.p1b_identity"""
import numpy as np
import torch

from pat347.boot import fmt, rel
from pat347.top1_model import Top1
from pat347.top1_train import load

RUNS = [(ds, 96, f'pat347/top1/{o}', t) for ds, o in (('ETTm1', 'out'), ('weather', 'out_weather'), ('traffic', 'out_traffic'))
        for t in ('r_full_path', 'r_full_lie')] + \
       [(ds, 336, f'pat347/top1/out_{ds}_H336', 'r_full_path') for ds in ('ETTm1', 'weather', 'traffic', 'ETTh2', 'ETTm2', 'electricity')]


def setI(model, on):
    for m in model.modules():
        if hasattr(m, 'needs_x'):
            m.force_identity = on


@torch.no_grad()
def run(model, g, bs):
    po, poI, dd, cc = [], [], 0.0, 0.0
    for i in range(0, len(g['Y']), bs):
        D, V, X, Y = (g[k][i:i + bs].to('cuda') for k in ('D', 'V', 'X', 'Y'))
        setI(model, False); y0 = model(D, V, X)
        setI(model, True); y1 = model(D, V, X)
        po.append(((y0 - Y) ** 2).mean((1, 2)).cpu()); poI.append(((y1 - Y) ** 2).mean((1, 2)).cpu())
        dd += float(((y1 - y0) ** 2).double().sum()); cc += float(((y0 - V) ** 2).double().sum())
    return torch.cat(po).numpy(), torch.cat(poI).numpy(), (dd / cc) ** 0.5


for ds, H, run_dir, tag in RUNS:
    npz = f'pat347/top1/{ds}_top1.npz' if H == 96 else f'pat347/top1/{ds}_top1_H{H}.npz'
    variant, arm, pos = tag.split('_')
    model = Top1(arm, pos, resid=True).cuda().eval()
    model.load_state_dict(torch.load(f'{run_dir}/ckpt_{tag}/checkpoint.pth', map_location='cuda'))
    g = load(npz, 'test', 'cuda', variant)
    po, poI, mv = run(model, g, max(1, 1792 // g['Y'].shape[1] // (1 if H == 96 else 4)))
    old = np.load(f'{run_dir}/{tag}.npz')
    assert np.allclose(po, old['model'], rtol=1e-3, atol=1e-6), tag
    print(f'{ds} H{H} {tag}: test {po.mean():.5f} -> A=I {poI.mean():.5f} ({fmt(rel(poI, po, H))}) | '
          f'prediction move rms(yI - y)/rms(y - r) {mv:.3f} | model vs r {fmt(rel(po, old["r"], H))}, A=I vs r {fmt(rel(poI, old["r"], H))}', flush=True)
    del g, model
    torch.cuda.empty_cache()

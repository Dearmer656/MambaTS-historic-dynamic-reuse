"""PAT-347: official FreshCast on a frozen iTransformer (L = 96, PAT-315 checkpoints) -- reproduction check against the paper.
Run from the MambaTS-pytorch root (its iTransformer / data code); fc_official is imported by file path.
Per (dataset, H, forecaster seed): w on the 100 validation origins x channels x steps, then every test origin and channel:
  per-origin fc MSE (mean over channels x steps) and per-(origin, channel) MSE / MAE saved to OUT/itr_{CODE}_H{H}_s{SEED}_perorigin.npz (for paired bootstrap).
  base = forecaster MSE, fc = f + w (r - f), r_only = trained RKR forecast, ur_only = untrained rule, fc_ur = f + w_ur (r_u - f).
usage: ITR_L=96 ITR_H=H python /path/fc_eval_itr.py CODE SEED FC_DIR OUT_JSON_DIR"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
spec = importlib.util.spec_from_file_location('fc_official', Path(__file__).with_name('fc_official.py'))
fc = importlib.util.module_from_spec(spec); spec.loader.exec_module(fc)
from data_provider.data_factory import data_provider                            # noqa: E402  (MambaTS-pytorch)
from patchmem.eval_itransformer_pure_icl import load_base, H, L                  # noqa: E402

NAME = {'E': 'ETTh2', 'M1': 'ETTm1', 'M2': 'ETTm2', 'W': 'weather', 'T': 'traffic', 'EL': 'electricity'}
code, seed, fc_dir, out_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
assert L == 96
t0 = time.time()
exp, ckpt, setting = load_base(code, seed)
dev = exp.device
S = fc.Series(NAME[code], str(Path(fc_dir).resolve().parents[1] / 'dataset'), dev)
ck = torch.load(f'{fc_dir}/fc_H{H}.pt')
model = fc.RKR().to(dev); model.load_state_dict(ck['model']); model.eval()
ur = {k: v.to(dev) for k, v in ck['ur'][S.name].items()}
args = exp.args
old = args.seq_len; args.seq_len = S.b[1]                                        # border1 of the test split = 0 -> whole series
ds, _ = data_provider(args, 'test'); args.seq_len = old
Xc = torch.as_tensor(np.asarray(ds.data_x), dtype=torch.float32)
Mc = torch.as_tensor(np.asarray(ds.data_stamp), dtype=torch.float32)
assert len(Xc) == S.b[2] and torch.allclose(Xc.to(dev), S.X[:S.b[2]], atol=1e-4), 'standardization / split mismatch'
kh = torch.arange(H, device=dev)


@torch.no_grad()
def sweep(origins, w=None, w_u=None, bs=16):
    keys = ('ee', 'ed', 'dd', 'eu', 'uu', 'fc', 'fcu', 'rr', 'uo', 'n')
    a = {k: torch.zeros((), dtype=torch.float64, device=dev) for k in keys}
    off = torch.arange(-L, 0)
    po = torch.zeros(len(origins), dtype=torch.float64, device=dev)              # per-origin squared error of fc (test sweep)
    pc = torch.zeros(len(origins), S.C, dtype=torch.float64, device=dev)         # per-origin, per-channel squared error of fc
    pa = torch.zeros(len(origins), S.C, dtype=torch.float64, device=dev)         # per-origin, per-channel absolute error of fc
    for i in range(0, len(origins), bs):
        ob = origins[i:i + bs]
        F = exp.model(Xc[ob[:, None] + off].to(dev), Mc[ob[:, None] + off].to(dev), None, None).float()   # b H C
        for j, t0_ in enumerate(ob.tolist()):
            for c in fc.chunks(S.C, dev):
                t = torch.full_like(c, t0_)
                r, ru = fc.memory_forecast(S, model, t, c, H, ur)
                y = S.X[t[:, None] + kh, c[:, None]].double()
                f = F[j][:, c].T.double()
                e, d, du = y - f, r.double() - f, ru.double() - f
                a['ee'] += e.square().sum(); a['ed'] += (e * d).sum(); a['dd'] += d.square().sum()
                a['eu'] += (e * du).sum(); a['uu'] += du.square().sum(); a['n'] += e.numel()
                a['rr'] += (y - r.double()).square().sum(); a['uo'] += (y - ru.double()).square().sum()
                if w is not None:
                    a['fc'] += (e - w * d).square().sum(); a['fcu'] += (e - w_u * du).square().sum()
                    po[i + j] += (e - w * d).square().sum()
                    pc[i + j, c] += (e - w * d).square().sum(1) / H
                    pa[i + j, c] += (e - w * d).abs().sum(1) / H
    out = {k: float(v) for k, v in a.items()}
    out['po'] = (po / (S.C * H)).cpu().numpy()
    out['pc'], out['pa'] = pc.cpu().numpy(), pa.cpu().numpy()
    return out


v = sweep(S.val_origins(H))
w = min(max(v['ed'] / max(v['dd'], 1e-12), 0.0), 1.0)
w_u = min(max(v['eu'] / max(v['uu'], 1e-12), 0.0), 1.0)
print(f'[val] w {w:.3f} w_untrained {w_u:.3f} ({time.time() - t0:.0f}s)', flush=True)
te = sweep(S.test_origins(H), w, w_u)
n = te['n']
res = dict(dataset=S.name, code=code, H=H, L=L, forecaster='iTransformer', seed=seed, checkpoint=str(ckpt), w=w, w_untrained=w_u,
           n_test_origins=len(S.test_origins(H)), base=te['ee'] / n, fc=te['fc'] / n, fc_untrained=te['fcu'] / n,
           r_only=te['rr'] / n, untrained_only=te['uo'] / n)
res['gain_fc'] = 100 * (res['base'] - res['fc']) / res['base']
res['gain_fc_untrained'] = 100 * (res['base'] - res['fc_untrained']) / res['base']
print(json.dumps(res), flush=True)
Path(out_dir).mkdir(parents=True, exist_ok=True)
Path(f'{out_dir}/itr_{code}_H{H}_s{seed}.json').write_text(json.dumps(res, indent=1))
to = S.test_origins(H).cpu().numpy()
assert abs(te['po'].mean() - res['fc']) < 1e-6 * max(1.0, res['fc']), (te['po'].mean(), res['fc'])
assert np.allclose(te['pc'].mean(1), te['po'], rtol=1e-6, atol=1e-9)
np.savez(f'{out_dir}/itr_{code}_H{H}_s{seed}_perorigin.npz', t=to, fc=te['po'], fc_mse_c=te['pc'], fc_mae_c=te['pa'])
print(f'[done] {time.time() - t0:.0f}s', flush=True)

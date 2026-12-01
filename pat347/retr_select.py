"""PAT-347: per-channel retriever selection + retrieval-only test.
Selection: 100 evenly spaced validation origins whose 768-step future lies inside the validation split; per channel the
(P, M) x k x w combination minimising the mean over H in 96/192/336/720 of the prefix-H MSE.
Test: retrieval-only on exactly the test origins of each H (same as the trained arms), per-window MSE/MAE saved.
usage: python -m pat347.select --root_path R --data_path F --out DIR"""
import argparse
import itertools
import os

import numpy as np
import torch

from data_provider.data_loader import RetrResidual
from pat347.freshcast import HMAX, HS, KS, PERIODS, WS, Retriever

ap = argparse.ArgumentParser()
ap.add_argument('--root_path'); ap.add_argument('--data_path'); ap.add_argument('--out'); ap.add_argument('--bs', type=int, default=8)
a = ap.parse_args()
name = a.data_path.split('.')[0]
dev = 'cuda'
mk = lambda flag, H: RetrResidual(a.root_path, flag=flag, size=[672, 96, H], data_path=a.data_path)
val = mk('val', 96)
retr = Retriever(val.full, PERIODS[name], dev)
C = val.n_var
lo, hi = val.b1 + val.seq_len, val.b2 - HMAX
T = torch.tensor(np.round(np.linspace(lo, hi, 100)).astype(np.int64), device=dev)
print(name, 'C', C, 'val origins', int(T[0]), '..', int(T[-1]), flush=True)
Xd = retr.X
Wt = torch.tensor(WS, device=dev)
# loss[s, k, w, c] accumulated over origins: mean over HS of the prefix-H MSE
loss = torch.zeros(8, len(KS), len(WS), C, device=dev, dtype=torch.float64)
for b in range(0, len(T), a.bs):
    t = T[b:b + a.bs]
    S, Sh = retr.variants(t)                                              # [B, 8, C, HMAX], [B, 5, C, HMAX]
    Y = Xd[t[:, None] + torch.arange(HMAX, device=dev)].transpose(1, 2)   # [B, C, HMAX]
    for wi, w in enumerate(WS):
        R = (w * S[:, :, None] + (1 - w) * Sh[:, None]).clamp(-1000, 1000)   # [B, 8, 5, C, HMAX]
        e2 = (R - Y[:, None, None]) ** 2
        l = sum(e2[..., :H].mean(-1) for H in HS) / len(HS)               # [B, 8, 5, C]
        loss[:, :, wi] += l.sum(0).double()
flat = loss.permute(3, 0, 1, 2).reshape(C, -1)
best = flat.argmin(1).cpu().numpy()
si, ki, wi = np.unravel_index(best, (8, len(KS), len(WS)))
os.makedirs(a.out, exist_ok=True)
np.savez(os.path.join(a.out, f'{name}_retr_params.npz'), si=si, ki=ki, wi=wi, val_loss=(flat.min(1).values / len(T)).cpu().numpy())
sv = retr.svars
print('chosen (P, M, k, w) counts:')
from collections import Counter
print(Counter((sv[s][0], sv[s][1], KS[k], WS[w]) for s, k, w in zip(si, ki, wi)).most_common(12))
print('val loss (mean over channels):', float(flat.min(1).values.mean() / len(T)))
retr.set_params(si, ki, wi)
for H in HS:
    te = mk('test', H)
    mse, mae = [], []
    for b in range(0, len(te), a.bs * 8):
        idx = range(b, min(b + a.bs * 8, len(te)))
        t = torch.tensor([te.origin(i) for i in idx], device=dev)
        R = retr(t)[:, :H]
        Y = torch.stack([torch.as_tensor(te[i][1][:H], dtype=torch.float32) for i in idx]).to(dev)
        d = R - Y
        mse.append((d ** 2).mean((1, 2)).cpu()); mae.append(d.abs().mean((1, 2)).cpu())
    mse, mae = torch.cat(mse).numpy(), torch.cat(mae).numpy()
    np.savez(os.path.join(a.out, f'p347_{name}_retr_H{H}.npz'), mse=mse, mae=mae)
    print(f'retrieval-only test H{H} n {len(mse)} mse {mse.mean():.4f} mae {mae.mean():.4f}', flush=True)

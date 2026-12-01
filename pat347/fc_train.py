"""PAT-347: train the official FreshCast RKR for one H (shared across the 7 datasets) and save it with the per-dataset
untrained-rule fit (eps_c, chosen grid) on the validation origins.
usage: python -m pat347.fc_train H OUT_DIR"""
import sys
import time

import torch

from pat347 import fc_official as fc

H, out = int(sys.argv[1]), sys.argv[2]
dev = 'cuda'
t0 = time.time()
series = {n: fc.Series(n, './dataset', dev) for n in fc.DATASETS}
eps, ur = {}, {}
for n, S in series.items():
    eps[n], ur[n] = fc.untrained_fit(S, S.val_origins(H).to(dev), H)
    print(f'[untrained] {n} H{H} eps mean {float(eps[n].mean()):.4f} ({time.time() - t0:.0f}s)', flush=True)
model, hist = fc.train_rkr(series, eps, H, seed=0, log=lambda s: print(s, flush=True))
print('params', sum(p.numel() for p in model.parameters()))
torch.save(dict(model=model.state_dict(), eps={k: v.cpu() for k, v in eps.items()},
                ur={k: {a: b.cpu() for a, b in v.items()} for k, v in ur.items()}, hist=hist), f'{out}/fc_H{H}.pt')
print(f'[done] {out}/fc_H{H}.pt ({time.time() - t0:.0f}s)', flush=True)

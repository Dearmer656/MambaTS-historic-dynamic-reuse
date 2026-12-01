"""PAT-347 diagnosis: MSE of R vs model y_hat on train / val / test (ETTh1), for a trained residual checkpoint and for the
same model with zero head (must equal R). Masked MSE over HMAX and over the first 96 leads.
usage: python -m pat347.diag CKPT_DIR POS"""
import sys
from types import SimpleNamespace
import numpy as np, torch
from torch.utils.data import DataLoader
from data_provider.data_loader import RetrResidual
from models.timer_xl import Model
from pat347.freshcast import PERIODS, Retriever
ck, pos = sys.argv[1], sys.argv[2]
cfg = SimpleNamespace(input_token_len=96, d_model=1024, output_attention=False, dropout=0.1, n_heads=8, covariate=False, flash_attention=False,
                      pos=pos, e_layers=1, d_ff=2048, activation='relu', output_token_len=96, use_norm=True, residual=True)
m = Model(cfg).cuda(); m.load_state_dict(torch.load(f'checkpoints/{ck}/checkpoint.pth')); m.eval()
mk = lambda f: RetrResidual('./dataset/ETT-small/', flag=f, size=[672, 96, 96], data_path='ETTh1.csv')
tr = mk('train'); retr = Retriever(tr.full, PERIODS['ETTh1'], 'cuda'); p = np.load('pat347/out/ETTh1_retr_params.npz'); retr.set_params(p['si'], p['ki'], p['wi'])
for f in ('train', 'val', 'test'):
    d = mk(f); acc = np.zeros(6); n = 0
    with torch.no_grad():
        for x, y, mask, t in DataLoader(d, batch_size=64):
            x, y, mask, t = x.float().cuda(), y.float().cuda(), mask.cuda(), t.cuda()
            R = retr(t); out = m(x, None, None, R); mm = mask[:, :, None].float()
            for j, z in enumerate((R, out)):
                e = (z - y) ** 2
                acc[3 * j] += float((e * mm).sum() / 7); acc[3 * j + 1] += float(e[:, :96].mean((1, 2)).sum())
            acc[2] += float(mm.sum()); n += len(x)
    print(f'{f:5s} n {n}: 768-masked  R {acc[0] / acc[2]:.4f}  model {acc[3] / acc[2]:.4f} | first 96  R {acc[1] / n:.4f}  model {acc[4] / n:.4f}', flush=True)

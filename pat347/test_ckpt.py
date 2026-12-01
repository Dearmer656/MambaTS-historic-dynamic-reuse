"""grad_ckpt gives identical loss and gradients (dropout on, same seed)."""
from types import SimpleNamespace
import torch
from models.timer_xl import Model
for pos in ('rope', 'path', 'lie'):
    g = []
    for ck in (False, True):
        cfg = SimpleNamespace(input_token_len=96, d_model=64, output_attention=False, dropout=0.1, n_heads=4, covariate=False, flash_attention=False,
                              pos=pos, e_layers=3, d_ff=128, activation='relu', output_token_len=96, use_norm=True, residual=True, grad_ckpt=ck)
        torch.manual_seed(0); m = Model(cfg).double().cuda().train()
        x = torch.randn(2, 672, 5, dtype=torch.float64, device='cuda'); R = torch.randn(2, 768, 5, dtype=torch.float64, device='cuda')
        torch.manual_seed(1); l = m(x, None, None, R).pow(2).mean(); l.backward()
        g.append((float(l), torch.cat([p.grad.flatten() for p in m.parameters()])))
    print(pos, 'loss diff', abs(g[0][0] - g[1][0]), 'grad max diff', float((g[0][1] - g[1][1]).abs().max()))
    assert abs(g[0][0] - g[1][0]) < 1e-12 and (g[0][1] - g[1][1]).abs().max() < 1e-9
print('OK')

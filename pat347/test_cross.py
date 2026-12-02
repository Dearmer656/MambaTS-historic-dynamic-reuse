"""PAT-347 checks for the cross-channel (Timer-XL multivariate) top-1 model. usage: python -m pat347.test_cross (CPU is fine)
1. cross=False output unchanged by the refactor path (n_vars = 1) = per-channel independence: editing channel b never changes channel a.
2. cross=True: channel a's output depends on channel b's D (information flows across channels).
3. causality over token positions: output block k (v_k) of channel a does not depend on V blocks > k of any channel.
4. resid model starts exactly at V; micro-batched gradient == full-batch gradient (dropout off)."""
import torch

from pat347.top1_model import Top1

torch.manual_seed(0)
B, C, T = 3, 4, 96
D, V, X = torch.randn(B, C, T), torch.randn(B, C, T), torch.randn(B, C, T)
for pos in ('rope', 'path', 'lie'):
    for cross in (False, True):
        m = Top1('full', pos, resid=True, cross=cross, d_model=64, d_ff=128, n_heads=4, dropout=0.0).eval()
        assert torch.allclose(m(D, V, X), V), 'resid start'
        torch.nn.init.normal_(m.head.weight, std=0.1)
        y = m(D, V, X)
        D2 = D.clone(); D2[:, 1] += torch.randn(B, T)
        X2 = X.clone()
        dy = (m(D2, V, X2) - y).abs()
        if cross:
            assert dy[:, 0].max() > 1e-6, f'{pos}: no cross-channel flow'
        else:
            assert dy[:, 0].max() < 1e-6, f'{pos}: per-channel leaked'
        for k in range(2):                                                       # change V block k+1.. of all channels
            V2 = V.clone(); V2[:, :, 32 * (k + 1):] += torch.randn(B, C, T - 32 * (k + 1))
            d = (m(D, V2, X) - V2 - (y - V)).abs()                             # head part only (resid adds V itself)
            assert d[:, :, :32 * (k + 1)].max() < 1e-5, f'{pos} cross={cross}: future V leaked into block {k}'
        print(f'{pos} cross={cross} ok')
# micro-batched gradient equals the full-batch gradient
m = Top1('full', 'path', resid=True, cross=True, d_model=64, d_ff=128, n_heads=4, dropout=0.0)
torch.nn.init.normal_(m.head.weight, std=0.1)
Y = torch.randn(B, C, T)
m.zero_grad(); ((m(D, V, X) - Y) ** 2).mean().backward()
g1 = [p.grad.clone() for p in m.parameters()]
m.zero_grad()
for j in range(B):
    s = slice(j, j + 1)
    (((m(D[s], V[s], X[s]) - Y[s]) ** 2).mean() / B).backward()
assert all(torch.allclose(a, p.grad, atol=1e-6, rtol=1e-4) for a, p in zip(g1, m.parameters())), 'micro-batch grad'
print('all checks ok')
# H = 336 (not a multiple of 32): shapes, start at V, causality over output blocks
for cross in (False, True):
    m = Top1('full', 'path', resid=True, cross=cross, d_model=64, d_ff=128, n_heads=4, dropout=0.0).eval()
    V3 = torch.randn(B, C, 336)
    assert torch.allclose(m(D, V3, X), V3)
    torch.nn.init.normal_(m.head.weight, std=0.1)
    y = m(D, V3, X); assert y.shape == (B, C, 336)
    V4 = V3.clone(); V4[:, :, 320:] += 1.0                                       # change only the last (padded) block
    assert ((m(D, V4, X) - V4) - (y - V3))[:, :, :320].abs().max() < 1e-5, 'H336 leak'
print('H336 checks ok')

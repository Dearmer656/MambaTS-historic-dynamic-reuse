"""PAT-347 P1b checks (CPU): nope arm builds and is causal; A=I intervention makes path / lie scores equal nope scores."""
import torch

from pat347.top1_model import Top1

torch.manual_seed(0)
B, C, T = 2, 3, 96
D, V, X = torch.randn(B, C, T), torch.randn(B, C, T), torch.randn(B, C, T)
m = Top1('full', 'nope', resid=True, d_model=64, d_ff=128, n_heads=4, dropout=0.0).eval()
assert torch.allclose(m(D, V, X), V)
for pos in ('path', 'lie'):
    a = Top1('full', pos, resid=True, d_model=64, d_ff=128, n_heads=4, dropout=0.0).eval()
    torch.nn.init.normal_(a.head.weight, std=0.1)
    b = Top1('full', 'nope', resid=True, d_model=64, d_ff=128, n_heads=4, dropout=0.0).eval()
    b.load_state_dict({k: v for k, v in a.state_dict().items() if k in b.state_dict()})
    for mod in a.modules():
        if hasattr(mod, 'needs_x'): mod.force_identity = True
    assert torch.allclose(a(D, V, X), b(D, V, X), atol=1e-5), pos
    for mod in a.modules():
        if hasattr(mod, 'needs_x'): mod.force_identity = False
    assert not torch.allclose(a(D, V, X), b(D, V, X), atol=1e-5), pos
print('p1b checks ok')

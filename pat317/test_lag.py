import io
from argparse import Namespace

import torch

from layers.SelfAttention_Family import LAG_MAX
from models.timer_xl import Model

C, P, H, B, D, K = 3, 4, 6, 2, 16, 2
ARMS = ('qklagb', 'qklagh')


def build(pos, seed=0):
    torch.manual_seed(seed)
    m = Model(Namespace(input_token_len=P, output_token_len=H, d_model=D, n_heads=K, e_layers=2, d_ff=32, dropout=.1, activation='relu',
                        covariate=False, flash_attention=False, output_attention=False, use_norm=False, pos=pos, sdpa=False))
    return m, torch.get_rng_state()


def atts(m):
    return [l.attention.inner_attention for l in m.blocks.attn_layers]


def run(m, x):
    return m.double().eval()(x, None, None)


def randomize(m):
    torch.manual_seed(5)
    for a in atts(m):
        a.lag_b.data.normal_()
        if a.lag_w is not None:
            a.lag_w.data.normal_()
    return m


def test_init_equals_nope(x):
    ref, state = build('nope')
    for pos in ARMS:
        m, s = build(pos)
        sd = m.state_dict()
        assert torch.equal(state, s)
        assert all(torch.equal(v, sd[k]) for k, v in ref.state_dict().items())
        assert torch.equal(run(m, x), run(ref, x))


def test_zero_w_equals_static(x):
    a, b = randomize(build('qklagb')[0]), randomize(build('qklagh')[0])
    for u, v in zip(atts(a), atts(b)):
        v.lag_b.data.copy_(u.lag_b.data)
        v.lag_w.data.zero_()
    assert torch.equal(run(a, x), run(b, x))
    assert (run(a, x) - run(build('nope')[0], x)).abs().max() > 1e-3


def test_explicit_loop(m, x, N):
    at, lay = atts(m)[0], m.blocks.attn_layers[0].attention
    h = m.embedding(x.permute(0, 2, 1).unfold(-1, P, P)).reshape(B, C * N, D)
    q, k, v = (f(h).view(B, C * N, K, D // K) for f in (lay.query_projection, lay.key_projection, lay.value_projection))
    out, _ = at(q, k, v, None, n_vars=C, n_tokens=N, x=h)
    e = at.attn_bias.emb.weight
    for b, a, c, i in ((0, 0, 0, 0), (1, 1, 2, N - 1), (0, 1, 1, N // 2)):
        t = c * N + i
        s = []
        for d in range(C):
            for j in range(i + 1):
                g = D ** .5 * at.lag_b[a, i - j]
                if at.lag_w is not None:
                    g = g + at.lag_w[a * LAG_MAX + i - j] @ h[b, t]
                s.append((q[b, t, a] @ k[b, d * N + j, a] + e[int(d == c), a]) / (D // K) ** .5 + g)
        w = torch.softmax(torch.stack(s), 0)
        want = sum(w[d * (i + 1) + j] * v[b, d * N + j, a] for d in range(C) for j in range(i + 1))
        assert (out[b, t, a] - want).abs().max() < 1e-10


def test_causal(m, x, N):
    z = x.clone()
    z[:, (N - 2) * P:] += 1
    y0, y1 = (run(m, u).view(B, N, H, C) for u in (x, z))
    assert torch.equal(y0[:, :N - 2], y1[:, :N - 2])
    assert (y0[:, N - 2:] - y1[:, N - 2:]).abs().max() > 1e-6


def test_gradient(m, x):
    loss = lambda: run(m, x).square().mean()
    m.zero_grad()
    loss().backward()
    for a in atts(m):
        for p in (a.lag_b, a.lag_w):
            if p is None:
                continue
            d, w, r = torch.randn_like(p), p.data.clone(), []
            for eps in (1e-5, -1e-5):
                p.data = w + eps * d
                r.append(loss().item())
            p.data = w
            g = float((p.grad * d).sum())
            assert p.grad.abs().sum() > 0 and abs((r[0] - r[1]) / 2e-5 - g) < 1e-6 * max(1, abs(g))


def test_gradient_at_init(x):
    for pos in ARMS:
        m = build(pos)[0]
        run(m, x).square().mean().backward()
        assert all(p.grad.norm() > 0 for a in atts(m) for p in (a.lag_b, a.lag_w) if p is not None)


def test_reload(m, x, pos):
    f = io.BytesIO()
    torch.save(m.state_dict(), f)
    f.seek(0)
    m2 = build(pos, seed=9)[0].double()
    m2.load_state_dict(torch.load(f))
    assert torch.equal(run(m2, x), run(m, x))


if __name__ == '__main__':
    for N in (7, 28):
        torch.manual_seed(1)
        x = torch.randn(B, N * P, C, dtype=torch.float64)
        test_init_equals_nope(x)
        test_zero_w_equals_static(x)
        test_gradient_at_init(x)
        for pos in ARMS:
            m = randomize(build(pos)[0]).double().eval()
            test_explicit_loop(m, x, N)
            test_causal(m, x, N)
            test_gradient(m, x)
            test_reload(m, x, pos)
            print('ok', N, pos)
    print('ALL OK')

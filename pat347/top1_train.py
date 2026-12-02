"""PAT-347 step 1: train / test one arm of the top-1 model on a cached dataset (pat347/top1_cache.py).
Recipe (= PAT-347 ETTm1 = Timer-XL official ETTh1 script): Adam lr 1e-4, type1 decay, batch 32 origins (x all channels), 10 epochs,
early stopping patience 3 on validation MSE, dropout 0.1, seed 2021. Checkpoint after every epoch + best.
Test: per-origin MSE (mean over channels x 96 steps) of the model; for arm full also with D permuted within (channel, candidate type)
across test origins (seed 0); plus A = V directly and the FreshCast r reference. Saves OUT/{arm}_{pos}.npz.
Variant 'top1' (step 1): V = top-1 continuation, D = X - R_top1, direct readout.
Variant 'r' (direction 1): V = FreshCast r, D = X - Rbar (Rbar = sum_i pi_i R_i), residual readout y = r + sd * head.
cross (6th arg 'cross'): Timer-XL multivariate (cross-channel) attention, tag suffix '_cross'. The batch of 32 origins is split into
micro-batches (gradient accumulation, loss weighted by micro-batch size, so the update equals the full-batch one up to dropout draws).
usage: python -m pat347.top1_train CACHE_NPZ ARM POS OUT_DIR [VARIANT] [cross]"""
import os
import random
import sys
import time

import numpy as np
import torch

from pat347.top1_model import Top1

EPOCHS, BS, LR, PATIENCE, SEED = 10, 32, 1e-4, 3, 2021
SCHED = os.environ.get('P347_SCHED', 'type1')   # P1b 'cos': lr = LR * (1 + cos(pi e / EPOCHS)) / 2 per epoch, all 10 epochs (no early stop)
TRANSPORT = ('w_proj', 'beta_proj', 'lie_basis_proj', 'lie_gen_proj')


def load(npz, split, dev, variant='top1'):
    """Arrays stay on the CPU when the split is large (Traffic); batches are moved to dev.
    'rx' (control): V = r, D replaced by the window-centred current window X - mean(X) (model input D / sd = Timer-XL normalised X)."""
    z = np.load(npz)
    g = {k: torch.as_tensor(z[f'{split}_{k}']) for k in ('X', 'R', 'V', 'Y', 'typ')}
    if variant in ('r', 'rx'):
        g['V'] = torch.as_tensor(z[f'{split}_r'])
        g['R'] = torch.as_tensor(z[f'{split}_Rbar'])
    g['D'] = g['X'] - (g['R'] if variant != 'rx' else g['X'].mean(-1, keepdim=True))
    if sum(v.numel() * v.element_size() for v in g.values()) < 4e9:
        g = {k: v.to(dev) for k, v in g.items()}
    return g


def shuffle_D(g, seed=0):
    """D permuted across origins inside every (channel, candidate type) group; returns D' and the fraction of moved cells."""
    rng = np.random.default_rng(seed)
    typ = g['typ'].cpu().numpy()
    N, C = typ.shape
    src = np.tile(np.arange(N)[:, None], (1, C))
    for c in range(C):
        for k in range(3):
            idx = np.nonzero(typ[:, c] == k)[0]
            src[idx, c] = idx[rng.permutation(len(idx))]
    moved = float((src != np.arange(N)[:, None]).mean())
    s = torch.as_tensor(src, device=g['D'].device)
    return g['D'][s, torch.arange(C, device=s.device)[None]], moved


def micro(C, cross, budget):
    """origins per forward: per-channel 1792 // C (as before); cross-channel bounded by the B x 8 heads x (6C)^2 score tensor."""
    return max(1, 1792 // C) if not cross else max(1, min(BS, int(budget // (8 * 36 * C * C))))


@torch.no_grad()
def per_origin(model, g, D=None, bs=None):
    model.eval()
    D = g['D'] if D is None else D
    bs = bs or micro(g['Y'].shape[1], model.cross, 4e8)
    dev = next(model.parameters()).device
    out = [((model(*(a[i:i + bs].to(dev) for a in (D, g['V'], g['X']))) - g['Y'][i:i + bs].to(dev)) ** 2).mean((1, 2))
           for i in range(0, len(g['Y']), bs)]
    return torch.cat(out).cpu().numpy()


def main(npz, arm, pos, out, variant='top1', cross=''):
    assert variant in ('top1', 'r', 'rx')
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    dev = 'cuda'
    os.makedirs(out, exist_ok=True)
    assert cross in ('', 'cross')
    cross = cross == 'cross'
    tag = (f'{arm}_{pos}' if variant == 'top1' else f'{variant}_{arm}_{pos}') + ('_cross' if cross else '') + ('' if SCHED == 'type1' else f'_{SCHED}')
    ck = f'{out}/ckpt_{tag}'
    os.makedirs(ck, exist_ok=True)
    tr, va, te = (load(npz, s, dev, variant) for s in ('train', 'val', 'test'))
    model = Top1(arm, pos, resid=variant in ('r', 'rx'), cross=cross).to(dev)
    mb = micro(tr['Y'].shape[1], cross, 1e8) if cross else BS
    print(f'variant {variant} arm {arm} pos {pos} params {sum(p.numel() for p in model.parameters())} | train {len(tr["Y"])} val {len(va["Y"])} '
          f'test {len(te["Y"])} origins x {tr["Y"].shape[1]} channels | cross {cross} micro-batch {mb}', flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best, bad, t0 = float('inf'), 0, time.time()
    gen = torch.Generator(device='cpu').manual_seed(SEED)
    init = {k: p.detach().clone() for k, p in model.named_parameters()}
    for ep in range(EPOCHS):
        if SCHED == 'cos':
            for gpar in opt.param_groups:
                gpar['lr'] = LR * 0.5 * (1 + np.cos(np.pi * ep / EPOCHS))
        gn = {'all': 0.0, 'transport': 0.0}; nst = 0
        model.train()
        perm = torch.randperm(len(tr['Y']), generator=gen).to(tr['Y'].device)
        tot, n = 0.0, 0
        for i in range(0, len(perm), BS):
            b = perm[i:i + BS]
            opt.zero_grad()
            for j in range(0, len(b), mb):
                m = b[j:j + mb]
                loss = ((model(tr['D'][m].to(dev), tr['V'][m].to(dev), tr['X'][m].to(dev)) - tr['Y'][m].to(dev)) ** 2).mean()
                (loss * len(m) / len(b)).backward()
                tot += float(loss) * len(m)
            gn['all'] += float(sum(p.grad.square().sum() for p in model.parameters() if p.grad is not None)) ** 0.5
            gn['transport'] += float(sum(p.grad.square().sum() for k, p in model.named_parameters() if p.grad is not None and any(t in k for t in TRANSPORT))) ** 0.5
            nst += 1
            opt.step(); n += len(b)
        v = float(per_origin(model, va).mean())
        torch.save(model.state_dict(), f'{ck}/ep{ep + 1}.pth')
        dist = {g: float(sum((p.detach() - init[k]).square().sum() for k, p in model.named_parameters() if (g == 'all') or any(t in k for t in TRANSPORT))) ** 0.5 for g in ('all', 'transport')}
        print(f'epoch {ep + 1} train {tot / n:.5f} val {v:.5f} lr {opt.param_groups[0]["lr"]:.1e} ({time.time() - t0:.0f}s) | grad norm all {gn["all"] / nst:.3e} '
              f'transport {gn["transport"] / nst:.3e} | dist from init all {dist["all"]:.3e} transport {dist["transport"]:.3e}', flush=True)
        if v < best:
            best, bad = v, 0
            torch.save(model.state_dict(), f'{ck}/checkpoint.pth')
        else:
            bad += 1
            if bad >= PATIENCE and SCHED == 'type1':
                print('early stopping'); break
        if SCHED == 'type1':
            for gpar in opt.param_groups:                                       # Timer-XL type1: lr * 0.1 ** epoch
                gpar['lr'] = LR * 0.1 ** (ep + 1)
    model.load_state_dict(torch.load(f'{ck}/checkpoint.pth'))
    res = dict(model=per_origin(model, te),
               A=((te['V'] - te['Y']) ** 2).mean((1, 2)).cpu().numpy(),
               r=((torch.as_tensor(np.load(npz)['test_r']).to(te['Y'].device) - te['Y']) ** 2).mean((1, 2)).cpu().numpy())
    if arm == 'full':
        Ds, moved = shuffle_D(te)
        assert moved >= 0.99, moved
        res['shuf'] = per_origin(model, te, Ds)
        print(f'shuffle moved {moved:.4f}')
    np.savez(f'{out}/{tag}.npz', **res)
    print(' | '.join(f'{k} {v.mean():.5f}' for k, v in res.items()), f'best val {best:.5f}', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:7])

"""PAT-347: peak GPU memory / step time of one training step (fwd + bwd), batch 4, per (dataset, mode, pos).
usage: python -m pat347.memprobe C LAYERS [pos ...]"""
import sys, time
from types import SimpleNamespace
import torch
from models.timer_xl import Model
C, L = int(sys.argv[1]), int(sys.argv[2])
for pos in sys.argv[3:]:
    for res in (False, True):
        cfg = SimpleNamespace(input_token_len=96, d_model=512, output_attention=False, dropout=0.1, n_heads=8, covariate=False, flash_attention=False,
                              pos=pos, e_layers=L, d_ff=2048, activation='relu', output_token_len=96, use_norm=True, residual=res, grad_ckpt=True)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            m = Model(cfg).cuda(); x = torch.randn(4, 672, C, device='cuda'); R = torch.randn(4, 768, C, device='cuda')
            for it in range(3):
                if it == 1: torch.cuda.synchronize(); t0 = time.time()
                out = m(x, None, None, R) if res else m(x, None, None)
                out.pow(2).mean().backward()
            torch.cuda.synchronize()
            print(f'C {C} L {L} {"res" if res else "dir"} {pos}: peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, {(time.time() - t0) / 2:.3f} s/step', flush=True)
        except torch.OutOfMemoryError:
            print(f'C {C} L {L} {"res" if res else "dir"} {pos}: OOM', flush=True)
        del m

"""PAT-347 residual arm: y_hat = R + model(x, R), R from the fixed per-channel retriever (pat347/freshcast.py).
Training: MSE over the HMAX = 768 leads whose label lies inside the split (mask). Validation (valid_last analogue): MSE over
the first output_token_len = 96 leads. Test: one forward per origin, prefix H for H in 96/192/336/720 (each H on the same
test origins as the official rolling test of the direct arm)."""
import os
import time

import numpy as np
import torch
from torch import optim

from data_provider.data_factory import data_provider
from exp.exp_forecast import Exp_Forecast
from pat347.freshcast import HS, PERIODS, Retriever
from utils.tools import EarlyStopping, adjust_learning_rate


class Exp_Residual(Exp_Forecast):
    def __init__(self, args):
        assert args.data == 'RetrResidual' and args.use_norm and args.retr_params
        super().__init__(args)
        tr, _ = self._get_data('train')
        name = args.data_path.split('.')[0]
        self.retr = Retriever(tr.full, PERIODS[name], self.device if isinstance(self.device, torch.device) else f'cuda:{self.device}')
        p = np.load(args.retr_params)
        self.retr.set_params(p['si'], p['ki'], p['wi'])

    def _get_data(self, flag):
        return data_provider(self.args, flag)

    def _fwd(self, batch):
        x, y, mask, t = batch
        dev = self.retr.X.device
        x, y, mask, t = x.float().to(dev), y.float().to(dev), mask.to(dev), t.long().to(dev)
        R = self.retr(t)
        return self.model(x, None, None, R), y, mask

    def vali(self, vali_data, vali_loader, criterion, is_test=False):
        H = self.args.output_token_len
        se, n = 0.0, 0
        self.model.eval()
        with torch.no_grad():
            for batch in vali_loader:
                out, y, mask = self._fwd(batch)
                assert bool(mask[:, :H].all())
                se += float(((out[:, :H] - y[:, :H]) ** 2).mean((1, 2)).sum())
                n += out.shape[0]
        self.model.train()
        return se / n

    def train(self, setting):
        train_data, train_loader = self._get_data('train')
        vali_data, vali_loader = self._get_data('val')
        path = os.path.join(self.args.checkpoints, setting)
        os.makedirs(path, exist_ok=True)
        early_stopping = EarlyStopping(self.args, verbose=True)
        model_optim = self._select_optimizer()
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(model_optim, T_max=self.args.tmax, eta_min=1e-8)
        C = train_data.n_var
        print('train', len(train_data), 'val', len(vali_data))
        for epoch in range(self.args.train_epochs):
            self.model.train()
            t0 = time.time()
            for i, batch in enumerate(train_loader):
                model_optim.zero_grad()
                out, y, mask = self._fwd(batch)
                m = mask[:, :, None].float()
                loss = (((out - y) ** 2) * m).sum() / (m.sum() * C)
                loss.backward()
                model_optim.step()
                if (i + 1) % 100 == 0:
                    print('\titers: {0}, epoch: {1} | loss: {2:.7f} | {3:.3f}s/it'.format(i + 1, epoch + 1, loss.item(), (time.time() - t0) / (i + 1)), flush=True)
            vali_loss = self.vali(vali_data, vali_loader, None)
            print('Epoch: {} cost time: {:.1f} | Vali Loss: {:.7f}'.format(epoch + 1, time.time() - t0, vali_loss), flush=True)
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print('Early stopping')
                break
            if self.args.cosine:
                scheduler.step()
            else:
                adjust_learning_rate(model_optim, epoch + 1, self.args)
        self.model.load_state_dict(torch.load(path + '/checkpoint.pth'), strict=False)
        return self.model

    def test(self, setting, test=0):
        if test:
            ck = torch.load(os.path.join(self.args.checkpoints, self.args.test_dir, self.args.test_file_name))
            self.model.load_state_dict(ck)
        self.model.eval()
        for H in HS:
            self.args.test_pred_len = H
            test_data, test_loader = self._get_data('test')
            mse, mae = [], []
            with torch.no_grad():
                for batch in test_loader:
                    out, y, mask = self._fwd(batch)
                    assert bool(mask[:, :H].all())
                    d = out[:, :H] - y[:, :H]
                    mse.append((d ** 2).mean((1, 2)).cpu())
                    mae.append(d.abs().mean((1, 2)).cpu())
            mse, mae = torch.cat(mse).numpy(), torch.cat(mae).numpy()
            print('== H', H, 'n', len(mse))
            print('mse:{}, mae:{}'.format(mse.mean(), mae.mean()), flush=True)
            if self.args.err_dir:
                os.makedirs(self.args.err_dir, exist_ok=True)
                np.savez(os.path.join(self.args.err_dir, f'{self.args.model_id}_H{H}.npz'), mse=mse, mae=mae)

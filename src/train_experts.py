# Train the 6 experts (raw / RevIN x lookback 24, 48, 96) for one dataset and one seed.
# Other kinds: --norms mix_raw,mix_revin (mixed-channel LSTM) or dlin_raw,dlin_revin (DLinear), see models.build_model.
# Guide: Phase B (B2). Adam lr 1e-3, MSE, up to 30 epochs, early stopping patience 3.
# If a checkpoint already exists it is skipped, so a stopped run can just be started again.
import argparse
import os
import time

import numpy as np
import torch

from data import load_data, get_borders, scale
from models import build_model
from utils import set_seed, log_run

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='ETTh1')           # ETTh1 or weather
parser.add_argument('--root', default='data')
parser.add_argument('--horizon', type=int, default=96)
parser.add_argument('--ref_len', type=int, default=96)   # val/test windows use this lookback for ALL experts
parser.add_argument('--norms', default='raw,revin')
parser.add_argument('--lookbacks', default='24,48,96')
parser.add_argument('--seed', type=int, default=2021)
parser.add_argument('--epochs', type=int, default=30)
parser.add_argument('--patience', type=int, default=3)
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--hidden', type=int, default=128)
parser.add_argument('--out', default='results')
args = parser.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
H = args.horizon


def get_batch(series, idx, offset, L):
    # series: [T, C] tensor, idx: window numbers. Returns x [B, L, C], y [B, H, C]
    start = idx[:, None] + offset
    x = series[start + torch.arange(L, device=series.device)]
    y = series[start + L + torch.arange(H, device=series.device)]
    return x, y


def evaluate(model, series, n_windows, offset, L, first=0):
    # mean MSE over windows, horizon and channels (windows before `first` are skipped)
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for s in range(first, n_windows, 256):
            idx = torch.arange(s, min(s + 256, n_windows), device=series.device)
            x, y = get_batch(series, idx, offset, L)
            err = ((model(x) - y) ** 2).mean(dim=(1, 2))
            total += err.sum().item()
            count += len(idx)
    return total / count


raw = load_data(os.path.join(args.root, args.data + '.csv'))
C = raw.shape[1]
os.makedirs(os.path.join(args.out, 'checkpoints'), exist_ok=True)
os.makedirs(os.path.join(args.out, 'curves'), exist_ok=True)
log_path = os.path.join(args.out, 'RUN_LOG.csv')

for norm in args.norms.split(','):
    for L in [int(l) for l in args.lookbacks.split(',')]:
        name = f'{args.data}_H{H}_{norm}_L{L}_s{args.seed}'
        ckpt = os.path.join(args.out, 'checkpoints', name + '.pt')
        if os.path.exists(ckpt):
            print('skip', name)
            continue

        set_seed(args.seed)
        # split borders use the reference lookback so all experts see the same val/test windows
        start, end = get_borders(args.data, len(raw), args.ref_len)
        data, mean, std = scale(raw, start, end)
        data = torch.tensor(data, device=device)
        train = data[start[0]:end[0]]
        val = data[start[1]:end[1]]
        n_train = len(train) - L - H + 1
        n_val = len(val) - args.ref_len - H + 1
        val_offset = args.ref_len - L              # shorter experts take the last L steps
        first = H                                  # drop the first H val windows (same for every method)

        model = build_model(norm, C, L, H, args.hidden).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)

        best, best_epoch, bad = 1e9, 0, 0
        t0 = time.time()
        # learning curve: one line per epoch (used for the plots in the paper)
        curve_path = os.path.join(args.out, 'curves', name + '.csv')
        with open(curve_path, 'w') as f:
            f.write('epoch,train_loss,val_mse,seconds\n')
        for epoch in range(args.epochs):
            model.train()
            perm = torch.randperm(n_train, device=device)
            total = torch.zeros(1, device=device)
            for s in range(0, n_train, args.batch_size):
                x, y = get_batch(train, perm[s:s + args.batch_size], 0, L)
                loss = ((model(x) - y) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.detach() * len(x)
            train_loss = total.item() / n_train      # average training loss of this epoch
            val_mse = evaluate(model, val, n_val, val_offset, L, first)
            print(f'{name} epoch {epoch + 1} train {train_loss:.4f} val_mse {val_mse:.4f} ({time.time() - t0:.0f}s)', flush=True)
            with open(curve_path, 'a') as f:
                f.write(f'{epoch + 1},{train_loss:.5f},{val_mse:.5f},{time.time() - t0:.0f}\n')
            if val_mse < best:
                best, best_epoch, bad = val_mse, epoch + 1, 0
                torch.save(model.state_dict(), ckpt + '.tmp')
            else:
                bad += 1
                if bad >= args.patience:
                    break

        os.replace(ckpt + '.tmp', ckpt)             # only a finished expert gets its final name
        log_run(log_path, step='train_expert', name=name, best_val_mse=round(best, 5),
                best_epoch=best_epoch, epochs_run=epoch + 1,
                seconds=round(time.time() - t0), device=device)

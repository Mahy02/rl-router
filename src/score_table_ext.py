# Score table of the EXTRA experts, same windows as score_table.py. Guide: step G2.
# Columns: the no-training experts from --rules (default last, repeat; also snaive, trend, fft), then the trained ones, default dlin_raw, dlin_revin (lookback 96)
# The first two need no training. Output: results/tables/<data>_H96_<split>_s<seed>_ext.npy (MSE) and _ext_mae.npy, [n_windows, 6].
# Put them next to the 6 LSTM columns of the normal table to get 12 experts.
import argparse
import os

import numpy as np
import torch

from data import load_data, get_borders, scale
from models import build_model
from simple_experts import last_value as last_fn, seasonal_naive, trend_line, season_fft

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='ETTh1')
parser.add_argument('--root', default='data')
parser.add_argument('--horizon', type=int, default=96)
parser.add_argument('--ref_len', type=int, default=96)
parser.add_argument('--seeds', default='2021,2022,2023')
parser.add_argument('--hidden', type=int, default=128)
parser.add_argument('--out', default='results')
parser.add_argument('--trained', default='dlin_raw,dlin_revin')   # trained extra experts to include (add mix_raw,mix_revin for the mixed-channel LSTM)
parser.add_argument('--rules', default='last,repeat')            # no-training experts, in this order: last, repeat, snaive, trend, fft
parser.add_argument('--period', type=int, default=24)            # cycle length in rows for snaive (24 for hourly data, 96 for ETTm, 144 for weather)
parser.add_argument('--only', default='')    # for a quick look: 'rules' = only the two rule experts (nothing is saved)
args = parser.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
H, L = args.horizon, args.ref_len
raw = load_data(os.path.join(args.root, args.data + '.csv'))
C = raw.shape[1]
start, end = get_borders(args.data, len(raw), L)
data, mean, std = scale(raw, start, end)
data = torch.tensor(data, device=device)
splits = {'val': 1, 'test': 2}
trained = args.trained.split(',')


def errors(forecast_fn, series, n_windows):
    mse, mae = [], []
    with torch.no_grad():
        for s in range(0, n_windows, 256):
            idx = torch.arange(s, min(s + 256, n_windows), device=series.device)
            x = series[idx[:, None] + torch.arange(L, device=series.device)]
            y = series[idx[:, None] + L + torch.arange(H, device=series.device)]
            diff = forecast_fn(x) - y
            mse.append((diff ** 2).mean(dim=(1, 2)).cpu())
            mae.append(diff.abs().mean(dim=(1, 2)).cpu())
    return torch.cat(mse).numpy(), torch.cat(mae).numpy()


last_value = lambda x: x[:, -1:, :].repeat(1, H, 1)                     # the last observed value, H times
repeat_block = lambda x: x[:, -H:, :] if H <= L else None               # the last H steps once more

for seed in args.seeds.split(','):
    cols = {s: [] for s in splits}
    cols_mae = {s: [] for s in splits}
    rule_fns = {'last': last_value, 'repeat': repeat_block,
                'snaive': lambda x: seasonal_naive(x, H, args.period),
                'trend': lambda x: trend_line(x, H),
                'fft': lambda x: season_fft(x, H)}
    experts = [(r, rule_fns[r]) for r in args.rules.split(',')]
    if args.only != 'rules':
        for norm in trained:
            model = build_model(norm, C, L, H, args.hidden).to(device)
            model.load_state_dict(torch.load(os.path.join(args.out, 'checkpoints', f'{args.data}_H{H}_{norm}_L{L}_s{seed}.pt'), map_location=device))
            model.eval()
            experts.append((norm, model))
    for name, fn in experts:
        for split, k in splits.items():
            series = data[start[k]:end[k]]
            n_windows = len(series) - L - H + 1
            mse, mae = errors(fn, series, n_windows)
            cols[split].append(mse)
            cols_mae[split].append(mae)
    for split in splits:
        mse, mae = np.stack(cols[split], 1), np.stack(cols_mae[split], 1)
        if args.only == 'rules':
            print(f'{args.data} seed {seed} {split}: column means (last, repeat) {mse.mean(0).round(4)}')
            continue
        os.makedirs(os.path.join(args.out, 'tables'), exist_ok=True)
        base = os.path.join(args.out, 'tables', f'{args.data}_H{H}_{split}_s{seed}_ext')
        np.save(base + '.npy', mse)
        np.save(base + '_mae.npy', mae)
        print('saved', base, mse.shape, flush=True)

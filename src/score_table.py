# Run every expert on every val and test window and save the errors. Guide: Phase C (C1).
# Output: results/tables/<data>_H96_<split>_s<seed>.npy with shape [n_windows, 6] (MSE)
#         and the same with _mae. Columns are the 6 experts in this fixed order:
#         raw_L24, raw_L48, raw_L96, revin_L24, revin_L48, revin_L96
# All experts use the SAME windows: the 96-step history, the shorter ones take the last 24/48.
# The tables keep ALL windows. Whoever uses them drops the first H rows (see headroom.py).
import argparse
import os

import numpy as np
import torch

from data import load_data, get_borders, scale
from models import build_model
from add_drift import add_drift

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='ETTh1')
parser.add_argument('--root', default='data')
parser.add_argument('--horizon', type=int, default=96)
parser.add_argument('--ref_len', type=int, default=96)
parser.add_argument('--norms', default='raw,revin')
parser.add_argument('--lookbacks', default='24,48,96')
parser.add_argument('--seeds', default='2021,2022,2023')
parser.add_argument('--hidden', type=int, default=128)
parser.add_argument('--out', default='results')
parser.add_argument('--ckpt', default='results/checkpoints')   # where the trained experts are
parser.add_argument('--drift_seed', type=int, default=0)         # another random drift schedule (extra training copies)
parser.add_argument('--only_val', action='store_true')          # skip the test split
parser.add_argument('--seg_min', type=int, default=100)         # shortest drift piece (rows)
parser.add_argument('--seg_max', type=int, default=400)         # longest drift piece (rows)
parser.add_argument('--only', type=int, default=0)             # 1 level shifts only, 2 scale changes only, 3 ramps only, 0 mix
parser.add_argument('--drift', action='store_true')            # run the experts on series with fake drift added
args = parser.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
H = args.horizon


def get_batch(series, idx, offset, L):
    # same as in train_experts.py: x [B, L, C], y [B, H, C]
    start = idx[:, None] + offset
    x = series[start + torch.arange(L, device=series.device)]
    y = series[start + L + torch.arange(H, device=series.device)]
    return x, y


def errors_per_window(model, series, n_windows, offset, L):
    # MSE and MAE of every window, averaged over the horizon and the channels
    model.eval()
    mse, mae = [], []
    with torch.no_grad():
        for s in range(0, n_windows, 256):
            idx = torch.arange(s, min(s + 256, n_windows), device=series.device)
            x, y = get_batch(series, idx, offset, L)
            diff = model(x) - y
            mse.append((diff ** 2).mean(dim=(1, 2)).cpu())
            mae.append(diff.abs().mean(dim=(1, 2)).cpu())
    return torch.cat(mse).numpy(), torch.cat(mae).numpy()


raw = load_data(os.path.join(args.root, args.data + '.csv'))
C = raw.shape[1]
os.makedirs(os.path.join(args.out, 'tables'), exist_ok=True)

# same borders and scaling as in training (lookback 96 for every expert)
start, end = get_borders(args.data, len(raw), args.ref_len)
data, mean, std = scale(raw, start, end)
splits = {'val': 1} if args.only_val else {'val': 1, 'test': 2}
series_of = {}
for split, k in splits.items():
    series_of[split] = data[start[k]:end[k]]
    if args.drift:
        # same fake drift for every seed (it is part of the dataset): val and test get different drift
        series_of[split], label = add_drift(series_of[split], args.drift_seed or k, args.seg_min, args.seg_max, args.only)
        n_win = len(label) - args.ref_len - H + 1
        np.save(os.path.join(args.out, 'tables', f'{args.data}_drift_label_{split}.npy'), label[args.ref_len - 1:args.ref_len - 1 + n_win])
    series_of[split] = torch.tensor(series_of[split], device=device)

os.makedirs(os.path.join(args.out, 'tables', 'parts'), exist_ok=True)

for seed in args.seeds.split(','):
    names = []
    for norm in args.norms.split(','):
        for L in [int(l) for l in args.lookbacks.split(',')]:
            names.append((norm, L, f'{args.data}_H{H}_{norm}_L{L}_s{seed}'))

    # one small file per expert and split, so a stopped run can just be started again
    for norm, L, name in names:
        part = {s: os.path.join(args.out, 'tables', 'parts', f'{name}_{s}.npy') for s in splits}
        if all(os.path.exists(p) for p in part.values()):
            continue
        ckpt = os.path.join(args.ckpt, name + '.pt')
        model = build_model(norm, C, L, H, args.hidden).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        for split, k in splits.items():
            series = series_of[split]
            n_windows = len(series) - args.ref_len - H + 1
            mse, mae = errors_per_window(model, series, n_windows, args.ref_len - L, L)
            np.save(part[split], np.stack([mse, mae], axis=1))      # [n_windows, 2]
        print('done', name, flush=True)

    # put the 6 experts side by side: [n_windows, 6]
    for split in splits:
        both = [np.load(os.path.join(args.out, 'tables', 'parts', f'{name}_{split}.npy'))
                for _, _, name in names]
        mse = np.stack([b[:, 0] for b in both], axis=1)
        mae = np.stack([b[:, 1] for b in both], axis=1)
        base = os.path.join(args.out, 'tables', f'{args.data}_H{H}_{split}_s{seed}')
        np.save(base + '.npy', mse)
        np.save(base + '_mae.npy', mae)
        print('saved', base, mse.shape, flush=True)

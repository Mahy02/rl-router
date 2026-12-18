# Hints that need the experts' forecasts. Guide: step G3.
# For every window (same windows and experts as score_table.py) save, from the 96 steps the experts can see:
#   dist   [6] how far each expert's forecast is from the average forecast of the 6 experts   (known at time t)
#   early  [6] error of each expert on the FIRST 24 steps of its forecast                      (known 24 steps later)
# Output: results/tables/<data>_H96_<split>_s<seed>_hints.npy with shape [n_windows, 12]
import argparse
import os

import numpy as np
import torch

from data import load_data, get_borders, scale
from models import build_model

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='ETTh1')
parser.add_argument('--root', default='data')
parser.add_argument('--horizon', type=int, default=96)
parser.add_argument('--ref_len', type=int, default=96)
parser.add_argument('--seeds', default='2021,2022,2023')
parser.add_argument('--splits', default='val')       # the test split is only built when the design is frozen
parser.add_argument('--hidden', type=int, default=128)
parser.add_argument('--out', default='results')
args = parser.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
H, R = args.horizon, args.ref_len
raw = load_data(os.path.join(args.root, args.data + '.csv'))
C = raw.shape[1]
start, end = get_borders(args.data, len(raw), R)
data, mean, std = scale(raw, start, end)
data = torch.tensor(data, device=device)
combos = [(norm, L) for norm in ['raw', 'revin'] for L in [24, 48, 96]]     # same column order as score_table.py

for seed in args.seeds.split(','):
    models = []
    for norm, L in combos:
        m = build_model(norm, C, L, H, args.hidden).to(device)
        m.load_state_dict(torch.load(os.path.join(args.out, 'checkpoints', f'{args.data}_H{H}_{norm}_L{L}_s{seed}.pt'), map_location=device))
        models.append(m.eval())
    for split in args.splits.split(','):
        k = {'val': 1, 'test': 2}[split]
        series = data[start[k]:end[k]]
        n = len(series) - R - H + 1
        rows = []
        with torch.no_grad():
            for s in range(0, n, 256):
                idx = torch.arange(s, min(s + 256, n), device=device)
                x = series[idx[:, None] + torch.arange(R, device=device)]          # [B, 96, C]
                y = series[idx[:, None] + R + torch.arange(H, device=device)]
                f = torch.stack([m(x[:, R - L:]) for m, (norm, L) in zip(models, combos)])   # [6, B, H, C]
                dist = ((f - f.mean(0)) ** 2).mean(dim=(2, 3)).T                  # [B, 6]
                early = ((f[:, :, :24] - y[None, :, :24]) ** 2).mean(dim=(2, 3)).T
                rows.append(torch.cat([dist, early], 1).cpu())
        out = torch.cat(rows).numpy()
        np.save(os.path.join(args.out, 'tables', f'{args.data}_H{H}_{split}_s{seed}_hints.npy'), out)
        print('saved', args.data, seed, split, out.shape, flush=True)

# Extension (after the main test): the plain average of the 6 experts' forecasts, the classic combination baseline.
# No training, no choices. Compared on the same test windows with the best single expert chosen on validation.
import argparse
import os
import numpy as np
import torch
from data import load_data, get_borders, scale
from models import build_model

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='ETTh1')
parser.add_argument('--seeds', default='2021,2022,2023')
parser.add_argument('--out', default='results')
args = parser.parse_args()
H, REF = 96, 96
raw = load_data(os.path.join('data', args.data + '.csv'))
C = raw.shape[1]
start, end = get_borders(args.data, len(raw), REF)
data, mean, std = scale(raw, start, end)
combos = [(n, L) for n in ['raw', 'revin'] for L in [24, 48, 96]]


def forecasts(split, seed):
    # returns per-window MSE of every single expert [n, 6] and of the average forecast [n]
    s = torch.tensor(data[start[split]:end[split]])
    n_win = len(s) - REF - H + 1
    single, avg = [], []
    models = []
    for norm, L in combos:
        m = build_model(norm, C, L, H, 128)
        m.load_state_dict(torch.load(f'{args.out}/checkpoints/{args.data}_H{H}_{norm}_L{L}_s{seed}.pt', map_location='cpu'))
        m.eval()
        models.append((m, L))
    with torch.no_grad():
        for b in range(0, n_win, 256):
            idx = torch.arange(b, min(b + 256, n_win))
            preds = []
            for m, L in models:
                st = idx[:, None] + REF - L
                x = s[st + torch.arange(L)]
                preds.append(m(x))
                y = s[st + L + torch.arange(H)]
            single.append(torch.stack([((p - y) ** 2).mean(dim=(1, 2)) for p in preds], 1))
            avg.append(((torch.stack(preds).mean(0) - y) ** 2).mean(dim=(1, 2)))
    return torch.cat(single).numpy(), torch.cat(avg).numpy()


for seed in args.seeds.split(','):
    v_single, v_avg = forecasts(1, seed)
    t_single, t_avg = forecasts(2, seed)
    best = v_single[H:].mean(0).argmin()
    bf = t_single[H:, best].mean()
    print(f'{args.data} seed {seed}: val  best single {v_single[H:].mean(0).min():.4f}  average of 6 {v_avg[H:].mean():.4f}')
    print(f'{args.data} seed {seed}: TEST best single {bf:.4f}  average of 6 {t_avg[H:].mean():.4f}  gain {100 * (bf - t_avg[H:].mean()) / bf:+.1f}%')

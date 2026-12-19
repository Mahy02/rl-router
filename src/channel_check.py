# Per-channel check (validation only, no router): does picking an expert for each channel separately give more room?
# Same 6 saved experts. We keep the error of every channel (table: windows x experts x channels).
import argparse
import os
import numpy as np
import torch
from data import load_data, get_borders, scale
from models import build_model

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='ETTh1')
parser.add_argument('--root', default='data')
parser.add_argument('--seeds', default='2021,2022,2023')
parser.add_argument('--blocks', default='100,200')
parser.add_argument('--out', default='results')
args = parser.parse_args()
H, REF = 96, 96
raw = load_data(os.path.join(args.root, args.data + '.csv'))
C = raw.shape[1]
start, end = get_borders(args.data, len(raw), REF)
data, mean, std = scale(raw, start, end)
val = torch.tensor(data[start[1]:end[1]])
n_win = len(val) - REF - H + 1
combos = [(n, L) for n in ['raw', 'revin'] for L in [24, 48, 96]]

for seed in args.seeds.split(','):
    path = os.path.join(args.out, 'tables', f'{args.data}_H{H}_val_s{seed}_channels.npy')
    if not os.path.exists(path):
        cols = []
        for norm, L in combos:
            model = build_model(norm, C, L, H, 128)
            model.load_state_dict(torch.load(f'{args.out}/checkpoints/{args.data}_H{H}_{norm}_L{L}_s{seed}.pt', map_location='cpu'))
            model.eval()
            errs = []
            with torch.no_grad():
                for s in range(0, n_win, 256):
                    idx = torch.arange(s, min(s + 256, n_win))
                    st = idx[:, None] + REF - L
                    x = val[st + torch.arange(L)]
                    y = val[st + L + torch.arange(H)]
                    errs.append(((model(x) - y) ** 2).mean(dim=1))      # [B, C]  mean over the 96 steps only
            cols.append(torch.cat(errs).numpy())
        np.save(path, np.stack(cols, axis=1))                           # [windows, 6, C]
    t = np.load(path)[H:]                                               # skip first 96 windows like everywhere else
    print(f'seed {seed}: table {t.shape}')
    # which expert is best for each channel over the whole validation part?
    print('  best expert per channel:', t.mean(0).argmin(0).tolist(), ' (0-5 = raw24,raw48,raw96,rev24,rev48,rev96)')
    best_all = t.mean(2).mean(0).argmin()                               # one expert for every channel
    for B in [int(b) for b in args.blocks.split(',')]:
        fix, one, per = [], [], []
        for st in range(0, len(t) - B + 1, B):
            b = t[st:st + B]; h = B // 2
            fix.append(b[h:, best_all, :].mean())                       # best single expert for all channels
            e = b[:h].mean(2).mean(0).argmin()                          # block rule, one expert for all channels
            one.append(b[h:, e, :].mean())
            pc = b[:h].mean(0).argmin(0)                                # block rule, own expert per channel
            per.append(np.mean([b[h:, pc[c], c].mean() for c in range(C)]))
        f, o, p = np.mean(fix), np.mean(one), np.mean(per)
        print(f'  blocks of {B}: one expert for all channels {100*(f-o)/f:+.1f}%   own expert per channel {100*(f-p)/f:+.1f}%')

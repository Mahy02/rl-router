# Extension (after the main test): combine the 6 experts' FORECASTS instead of picking one.
#   average  : plain average of the 6 forecasts
#   weighted : Hedge-style weights (softmax of minus eta x past relative errors, only windows already finished = t-96 and before)
#              eta is chosen on VALIDATION only from a small grid (eta = 0 is the plain average)
# Compared on the same test windows with the best single expert chosen on validation. Test read once, experts not retrained.
import argparse
import os
import numpy as np
import torch
from data import load_data, get_borders, scale
from models import build_model

parser = argparse.ArgumentParser()
parser.add_argument('--datasets', default='ETTh1,ETTh2,ETTm1,ETTm2,weather,electricity32,traffic32,exchange_rate')
parser.add_argument('--seeds', default='2021,2022,2023')
parser.add_argument('--out', default='results')
args = parser.parse_args()
H, REF = 96, 96
ETAS = [0.0, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
combos = [(n, L) for n in ['raw', 'revin'] for L in [24, 48, 96]]


def weights(table, eta):
    # window t only uses the errors of windows <= t-96 (they are finished)
    rel = table / table.mean(1, keepdims=True)
    cum = np.cumsum(rel, axis=0)
    known = np.zeros_like(rel)
    known[H:] = cum[:-H]
    z = -eta * known
    z -= z.max(1, keepdims=True)
    w = np.exp(z)
    return w / w.sum(1, keepdims=True)


def run(series, models, table, C):
    # returns per-window MSE and MAE of: the 6 single experts, the average, and the weighted mix for every eta
    s = torch.tensor(series)
    n_win = len(s) - REF - H + 1
    wts = [weights(table, e) for e in ETAS]
    single_mse, single_mae, single_ch = [], [], []
    mix_mse, mix_mae = [[] for _ in ETAS], [[] for _ in ETAS]
    with torch.no_grad():
        for b in range(0, n_win, 256):
            idx = torch.arange(b, min(b + 256, n_win))
            preds = []
            for m, L in models:
                st = idx[:, None] + REF - L
                preds.append(m(s[st + torch.arange(L)]))
            y = s[idx[:, None] + REF + torch.arange(H)]
            P = torch.stack(preds)                                    # [6, B, H, C]
            single_ch.append(((P - y) ** 2).mean(dim=2).permute(1, 0, 2))      # [B, 6, C]: error per channel (used by channel_router.py)
            single_mse.append(((P - y) ** 2).mean(dim=(2, 3)).T)
            single_mae.append((P - y).abs().mean(dim=(2, 3)).T)
            for k, w in enumerate(wts):
                wb = torch.tensor(w[b:b + len(idx)], dtype=torch.float32).T[:, :, None, None]
                mix = (P * wb).sum(0)
                mix_mse[k].append(((mix - y) ** 2).mean(dim=(1, 2)))
                mix_mae[k].append((mix - y).abs().mean(dim=(1, 2)))
    cat = lambda l: torch.cat(l).numpy()
    return cat(single_mse), cat(single_mae), [cat(x) for x in mix_mse], [cat(x) for x in mix_mae], cat(single_ch)


for data_name in args.datasets.split(','):
    rows = []
    if os.path.exists(f'{args.out}/avg_{data_name}.csv'):
        continue
    raw = load_data(os.path.join('data', data_name + '.csv'))
    C = raw.shape[1]
    start, end = get_borders(data_name, len(raw), REF)
    data, mean, std = scale(raw, start, end)
    os.makedirs(f'{args.out}/avg_parts', exist_ok=True)
    for seed in [int(x) for x in args.seeds.split(',')]:
        part = f'{args.out}/avg_parts/{data_name}_s{seed}.txt'
        if os.path.exists(part):                                       # finished before a restart: reuse the saved row
            rows.append(tuple(x if i == 0 else float(x) for i, x in enumerate(open(part).read().split(','))))
            rows[-1] = (rows[-1][0], int(rows[-1][1])) + rows[-1][2:]
            continue
        models = []
        for norm, L in combos:
            m = build_model(norm, C, L, H, 128)
            m.load_state_dict(torch.load(f'{args.out}/checkpoints/{data_name}_H{H}_{norm}_L{L}_s{seed}.pt', map_location='cpu'))
            m.eval()
            models.append((m, L))
        res = {}
        for split, k in [('val', 1), ('test', 2)]:
            table = np.load(f'{args.out}/tables/{data_name}_H{H}_{split}_s{seed}.npy')
            res[split] = run(data[start[k]:end[k]], models, table, C)
            np.save(f'{args.out}/tables/{data_name}_H{H}_{split}_s{seed}_channels.npy', res[split][4])
        v_sm, v_sa, v_mm, v_ma = res['val'][:4]
        t_sm, t_sa, t_mm, t_ma = res['test'][:4]
        best = v_sm[H:].mean(0).argmin()
        eta_i = int(np.argmin([x[H:].mean() for x in v_mm]))             # eta chosen on validation only
        bf, bf_mae = t_sm[H:, best].mean(), t_sa[H:, best].mean()
        avg, avg_mae = t_mm[0][H:].mean(), t_ma[0][H:].mean()
        wtd, wtd_mae = t_mm[eta_i][H:].mean(), t_ma[eta_i][H:].mean()
        rows.append((data_name, seed, bf, bf_mae, avg, avg_mae, ETAS[eta_i], wtd, wtd_mae))
        open(part, 'w').write(','.join(str(x) for x in rows[-1]))
        print(f'{data_name} seed {seed}: TEST best single {bf:.4f} | average {avg:.4f} ({100 * (bf - avg) / bf:+.1f}%) '
              f'| weighted eta {ETAS[eta_i]} {wtd:.4f} ({100 * (bf - wtd) / bf:+.1f}%)', flush=True)

    with open(f'{args.out}/avg_{data_name}.csv', 'w') as f:
        f.write('data,seed,best_single_mse,best_single_mae,average_mse,average_mae,eta,weighted_mse,weighted_mae\n')
        for r in rows:
            f.write(','.join(str(x) if isinstance(x, (str, int)) else f'{x:.5f}' for x in r) + '\n')

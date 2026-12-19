# Specialist experts (option B of the plan 2026-12-19). Guide: step H.
# Take the base expert (the one with the lowest VALIDATION error of the 6, same rule as the best fixed baseline)
# and fine-tune it a few epochs on training data with ONE kind of fake drift:
#   spec_level, spec_scale, spec_ramp, and a control that is fine-tuned the same way on CLEAN data.
# The control separates "more training" from "specialising". The 6 old experts are not touched.
# Fake drift goes into the TRAINING series only (a new drift pattern every epoch). Early stopping uses the validation
# series with the same kind of drift (control: clean validation). Test is never touched here.
# Then the score table of the 4 new experts on the CLEAN validation and test series is saved:
#   results/tables/<data>_H96_<split>_s<seed>_spec.npy (and _spec_mae.npy), columns: level, scale, ramp, control.
import argparse
import os
import time

import numpy as np
import torch

from data import load_data, get_borders, scale
from add_drift import add_drift
from models import build_model
from utils import set_seed

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='ETTh1')
parser.add_argument('--root', default='data')
parser.add_argument('--horizon', type=int, default=96)
parser.add_argument('--ref_len', type=int, default=96)
parser.add_argument('--seeds', default='2021,2022,2023')
parser.add_argument('--epochs', type=int, default=6)
parser.add_argument('--patience', type=int, default=2)
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--lr', type=float, default=5e-4)       # smaller than the first training (1e-3), it is fine-tuning
parser.add_argument('--hidden', type=int, default=128)
parser.add_argument('--out', default='results')
parser.add_argument('--score_drift', default='')    # folder of the fake-drift tables (e.g. results_drift): do not train, only score the saved specialists on the drifted validation / test series
args = parser.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
H, REF = args.horizon, args.ref_len
names6 = ['raw_L24', 'raw_L48', 'raw_L96', 'revin_L24', 'revin_L48', 'revin_L96']
kinds = [('level', 1), ('scale', 2), ('ramp', 3), ('control', 0)]


def get_batch(series, idx, L):
    x = series[idx[:, None] + torch.arange(L, device=series.device)]
    y = series[idx[:, None] + L + torch.arange(H, device=series.device)]
    return x, y


def window_errors(model, series, L):
    # one MSE and one MAE per window; the windows are the same as in score_table.py (lookback REF, short experts use the last L steps)
    n = len(series) - REF - H + 1
    mse, mae = [], []
    model.eval()
    with torch.no_grad():
        for s in range(0, n, 256):
            idx = torch.arange(s, min(s + 256, n), device=series.device)
            x = series[idx[:, None] + (REF - L) + torch.arange(L, device=series.device)]
            y = series[idx[:, None] + REF + torch.arange(H, device=series.device)]
            diff = model(x) - y
            mse.append((diff ** 2).mean(dim=(1, 2)).cpu())
            mae.append(diff.abs().mean(dim=(1, 2)).cpu())
    return torch.cat(mse).numpy(), torch.cat(mae).numpy()


raw = load_data(os.path.join(args.root, args.data + '.csv'))
C = raw.shape[1]
start, end = get_borders(args.data, len(raw), REF)
data, mean, std = scale(raw, start, end)
train_np = data[start[0]:end[0]]
val_np = data[start[1]:end[1]]
test_np = data[start[2]:end[2]]
os.makedirs(os.path.join(args.out, 'checkpoints'), exist_ok=True)
os.makedirs(os.path.join(args.out, 'tables'), exist_ok=True)

for seed in [int(s) for s in args.seeds.split(',')]:
    # base expert: lowest validation error of the 6 (windows after the first H, as everywhere)
    val_table = np.load(os.path.join(args.out, 'tables', f'{args.data}_H{H}_val_s{seed}.npy'))[H:]
    base = names6[val_table.mean(0).argmin()]
    norm, L = base.split('_L')[0], int(base.split('_L')[1])
    print(f'{args.data} seed {seed}: base expert = {base}', flush=True)
    base_state = torch.load(os.path.join(args.out, 'checkpoints', f'{args.data}_H{H}_{base}_s{seed}.pt'), map_location=device)

    cols = {'val': [], 'test': []}
    cols_mae = {'val': [], 'test': []}
    for kname, only in kinds:
        ckpt = os.path.join(args.out, 'checkpoints', f'{args.data}_H{H}_spec_{kname}_s{seed}.pt')
        set_seed(seed)
        model = build_model(norm, C, L, H, args.hidden).to(device)
        model.load_state_dict(base_state)
        if not os.path.exists(ckpt) and args.score_drift:
            raise SystemExit('no saved specialist: train first without --score_drift')
        if not os.path.exists(ckpt):
            opt = torch.optim.Adam(model.parameters(), lr=args.lr)
            # validation series for early stopping: same kind of drift as in training (control: clean)
            val_fit = val_np if only == 0 else add_drift(val_np, 1, only=only)[0]
            val_fit = torch.tensor(val_fit, device=device)
            n_val_fit = len(val_fit) - REF - H + 1
            best, bad = 1e9, 0
            t0 = time.time()
            for epoch in range(args.epochs):
                # a new drift pattern every epoch, so the specialist does not just memorize one
                tr = train_np if only == 0 else add_drift(train_np, 100 + epoch, only=only)[0]
                tr = torch.tensor(tr, device=device)
                n_train = len(tr) - L - H + 1
                model.train()
                perm = torch.randperm(n_train, device=device)
                for s in range(0, n_train, args.batch_size):
                    x, y = get_batch(tr, perm[s:s + args.batch_size], L)
                    loss = ((model(x) - y) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                v = window_errors(model, val_fit, L)[0][H:].mean()
                print(f'  {kname} epoch {epoch + 1} val {v:.4f} ({time.time() - t0:.0f}s)', flush=True)
                if v < best:
                    best, bad = v, 0
                    torch.save(model.state_dict(), ckpt)
                else:
                    bad += 1
                    if bad >= args.patience:
                        break
        model.load_state_dict(torch.load(ckpt, map_location=device))
        for split, series in [('val', val_np), ('test', test_np)]:
            if args.score_drift:                      # same fake drift as score_table.py --drift: seed 1 for val, 2 for test, pieces 100-400
                series = add_drift(series, 1 if split == 'val' else 2)[0]
            mse, mae = window_errors(model, torch.tensor(series, device=device), L)
            cols[split].append(mse)
            cols_mae[split].append(mae)
    for split in ['val', 'test']:
        base_path = os.path.join(args.score_drift or args.out, 'tables', f'{args.data}_H{H}_{split}_s{seed}_spec')
        np.save(base_path + '.npy', np.stack(cols[split], 1))
        np.save(base_path + '_mae.npy', np.stack(cols_mae[split], 1))
    m = np.stack(cols['val'], 1)[H:].mean(0)
    print(f'  validation MSE of level / scale / ramp / control: {np.round(m, 4)}  (base expert {base}: {val_table[:, names6.index(base)].mean():.4f})', flush=True)

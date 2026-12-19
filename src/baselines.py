# The simple ways to choose an expert, to compare with the router. Guide: step E1.
# Everything is chosen on the FIT windows only, then used on the EVAL windows, with the same windows for everybody.
#   --mode check : fit = first 70% of validation, eval = last 30% of validation  (while we are still building)
#   --mode test  : fit = all validation windows,  eval = all test windows       (final numbers, run once)
import argparse
import os

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from data import load_data, get_borders, scale
from features import make_features
from add_drift import add_drift

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='ETTh1')
parser.add_argument('--root', default='data')
parser.add_argument('--horizon', type=int, default=96)
parser.add_argument('--ref_len', type=int, default=96)
parser.add_argument('--seeds', default='2021,2022,2023')
parser.add_argument('--mode', default='check')
parser.add_argument('--out', default='results')
parser.add_argument('--seg_min', type=int, default=100)         # shortest drift piece (rows)
parser.add_argument('--seg_max', type=int, default=400)         # longest drift piece (rows)
parser.add_argument('--only', type=int, default=0)             # 1 level shifts only, 2 scale changes only, 3 ramps only, 0 mix
parser.add_argument('--drift', action='store_true')   # synthetic study: use the series with fake drift (same drift as score_table.py)
args = parser.parse_args()

H = args.horizon
names = ['raw_L24', 'raw_L48', 'raw_L96', 'revin_L24', 'revin_L48', 'revin_L96']

raw = load_data(os.path.join(args.root, args.data + '.csv'))
start, end = get_borders(args.data, len(raw), args.ref_len)
data, mean, std = scale(raw, start, end)
series = {'val': data[start[1]:end[1]], 'test': data[start[2]:end[2]]}
if args.drift:
    series = {'val': add_drift(series['val'], 1, args.seg_min, args.seg_max, args.only)[0], 'test': add_drift(series['test'], 2, args.seg_min, args.seg_max, args.only)[0]}


def load_table(split, seed, mae=False):
    f = f'{args.data}_H{H}_{split}_s{seed}' + ('_mae' if mae else '') + '.npy'
    path = os.path.join(args.out, 'tables', f)
    if mae and not os.path.exists(path):          # the MAE table is not here yet: report MSE only
        return np.full_like(load_table(split, seed), np.nan)
    return np.load(path)


def hand_rule(fit_feats, fit_table, eval_feats):
    # "if the level moved a lot in the last 24 steps, use the expert that is best on such windows, else the best fixed"
    # the size of "a lot" is chosen on the fit windows
    shift = np.abs(fit_feats[:, 2])
    best_all = fit_table.mean(0).argmin()
    best_choice, best_mse = None, 1e9
    for q in [50, 70, 90]:
        thr = np.percentile(shift, q)
        big = shift > thr
        if big.sum() < 20:
            continue
        expert_big = fit_table[big].mean(0).argmin()
        choice = np.where(big, expert_big, best_all)
        mse = fit_table[np.arange(len(fit_table)), choice].mean()
        if mse < best_mse:
            best_mse, best_choice = mse, (thr, expert_big)
    thr, expert_big = best_choice
    return np.where(np.abs(eval_feats[:, 2]) > thr, expert_big, best_all)


rows = []
for seed in [int(s) for s in args.seeds.split(',')]:
    val_table, val_mae = load_table('val', seed), load_table('val', seed, mae=True)
    val_feats = make_features(series['val'], val_table, args.ref_len, H)
    if args.mode == 'check':
        cut = H + int(0.7 * (len(val_table) - H))
        fit = (val_feats[H:cut], val_table[H:cut])
        ev = (val_feats[cut:], val_table[cut:], val_mae[cut:])
    else:
        test_table, test_mae = load_table('test', seed), load_table('test', seed, mae=True)
        test_feats = make_features(series['test'], test_table, args.ref_len, H)
        fit = (val_feats[H:], val_table[H:])
        ev = (test_feats[H:], test_table[H:], test_mae[H:])
    fit_feats, fit_table = fit
    ev_feats, ev_table, ev_mae = ev
    n = len(ev_table)
    idx = np.arange(n)

    picks = {}
    picks['best_fixed'] = np.full(n, fit_table.mean(0).argmin())
    picks['hand_rule'] = hand_rule(fit_feats, fit_table, ev_feats)
    forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=20, n_jobs=2, random_state=seed)
    forest.fit(fit_feats, fit_table / fit_table.mean(1, keepdims=True))   # learn each expert's relative error
    picks['supervised'] = forest.predict(ev_feats).argmin(1)
    picks['ideal'] = ev_table.argmin(1)

    for method, c in picks.items():
        rows.append((args.data, seed, args.mode, method, ev_table[idx, c].mean(), ev_mae[idx, c].mean(),
                     (c[1:] != c[:-1]).mean()))
    # random: pick uniformly, so the expected error is the average of all six columns (no luck involved)
    rows.append((args.data, seed, args.mode, 'random', ev_table.mean(), ev_mae.mean(), 5 / 6))
    print(f'{args.data} seed {seed}: best fixed = {names[picks["best_fixed"][0]] if picks["best_fixed"][0] < len(names) else picks["best_fixed"][0]}, {n} eval windows')

# print the table (average over seeds) and append every row to a csv
log = os.path.join(args.out, 'baselines.csv')
new_file = not os.path.exists(log)
with open(log, 'a') as f:
    if new_file:
        f.write('data,seed,mode,method,mse,mae,switches\n')
    for r in rows:
        f.write(f'{r[0]},{r[1]},{r[2]},{r[3]},{r[4]:.5f},{r[5]:.5f},{r[6]:.4f}\n')

print(f'\n{args.data} ({args.mode}), mean over seeds   [MSE | MAE | switches%]')
base = np.mean([r[4] for r in rows if r[3] == 'best_fixed'])
for method in ['best_fixed', 'random', 'hand_rule', 'supervised', 'ideal']:
    m = [r for r in rows if r[3] == method]
    mse = np.mean([r[4] for r in m])
    print(f'  {method:<11} {mse:.4f} | {np.mean([r[5] for r in m]):.4f} | {100 * np.mean([r[6] for r in m]):.0f}%'
          f'   vs best fixed {100 * (base - mse) / base:+.1f}%')

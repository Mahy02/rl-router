# Which new hints help? Quick check with the supervised forest (about a minute). Guide: step G3.
# Fit on the first 70% of validation, judge on the last 30%. The test table is not touched.
import argparse
import os

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from data import load_data, get_borders, scale
from features import make_features, hint_groups

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='ETTh1')
parser.add_argument('--root', default='data')
parser.add_argument('--seeds', default='2021,2022,2023')
parser.add_argument('--out', default='results')
args = parser.parse_args()
H, R = 96, 96

raw = load_data(os.path.join(args.root, args.data + '.csv'))
start, end = get_borders(args.data, len(raw), R)
data, mean, std = scale(raw, start, end)
series = data[start[1]:end[1]]
names = ['base', '+disagree', '+early', '+season', '+all three']
gains = {k: [] for k in names}
for seed in args.seeds.split(','):
    table = np.load(os.path.join(args.out, 'tables', f'{args.data}_H{H}_val_s{seed}.npy'))
    hints = np.load(os.path.join(args.out, 'tables', f'{args.data}_H{H}_val_s{seed}_hints.npy'))
    base = make_features(series, table, R, H)
    g = hint_groups(series, hints, R, H)
    sets = {'base': base,
            '+disagree': np.hstack([base, g['disagree']]),
            '+early': np.hstack([base, g['early']]),
            '+season': np.hstack([base, g['season']]),
            '+all three': np.hstack([base, g['disagree'], g['early'], g['season']])}
    cut = H + int(0.7 * (len(table) - H))
    fixed = table[cut:, table[H:cut].mean(0).argmin()].mean()
    for k, feats in sets.items():
        forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=20, n_jobs=2, random_state=int(seed))
        forest.fit(feats[H:cut], table[H:cut] / table[H:cut].mean(1, keepdims=True))
        pick = forest.predict(feats[cut:]).argmin(1)
        mse = table[cut:][np.arange(len(table) - cut), pick].mean()
        gains[k].append(100 * (fixed - mse) / fixed)
print(f'{args.data}: gain over best fixed on the check part (%), per seed and mean')
for k in names:
    print(f'  {k:<11} ' + ' '.join(f'{v:+5.1f}' for v in gains[k]) + f'   mean {np.mean(gains[k]):+.1f}')

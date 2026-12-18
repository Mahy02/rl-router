# Gate C: is there room for a router? Uses the VALIDATION tables only (test is not touched).
# best fixed = column with the lowest average error
# ideal selector = lowest number in each row, then averaged (upper bound, not a real method)
# The first H windows are dropped, the same as for every other method.
import argparse
import os

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='ETTh1')
parser.add_argument('--horizon', type=int, default=96)
parser.add_argument('--seeds', default='2021,2022,2023')
parser.add_argument('--split', default='val')
parser.add_argument('--out', default='results')
args = parser.parse_args()

names = ['raw_L24', 'raw_L48', 'raw_L96', 'revin_L24', 'revin_L48', 'revin_L96']
H = args.horizon

for seed in args.seeds.split(','):
    path = os.path.join(args.out, 'tables', f'{args.data}_H{H}_{args.split}_s{seed}.npy')
    table = np.load(path)[H:]                       # drop the first H windows
    col_mean = table.mean(0)
    best = col_mean.argmin()
    ideal_choice = table.argmin(1)
    ideal = table.min(1).mean()
    gap = 100 * (col_mean[best] - ideal) / col_mean[best]
    switches = (ideal_choice[1:] != ideal_choice[:-1]).mean()

    print(f'\n{args.data} {args.split} seed {seed}  ({len(table)} windows)')
    for n, m in zip(names, col_mean):
        print(f'  {n:10s} {m:.4f}' + ('   <- best fixed' if n == names[best] else ''))
    print(f'  ideal selector {ideal:.4f}  -> {gap:.1f}% better than best fixed')
    print('  how often the ideal selector picks each expert:',
          ' '.join(f'{n}={100 * (ideal_choice == i).mean():.0f}%' for i, n in enumerate(names)))
    print(f'  ideal selector changes its choice in {100 * switches:.0f}% of the steps')

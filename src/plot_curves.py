# Plot the learning curves (train loss and val MSE per epoch) of the 6 experts.
# Reads results/curves/*.csv, writes results/figures/curves_<data>_s<seed>.png
# Example: python src/plot_curves.py --data weather --seed 2021
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='ETTh1')
parser.add_argument('--horizon', type=int, default=96)
parser.add_argument('--seed', type=int, default=2021)
parser.add_argument('--out', default='results')
parser.add_argument('--prefix', default='')            # '' = the 6 LSTM experts, 'dlin_' = DLinear, 'mix_' = mixed-channel LSTM
parser.add_argument('--lookbacks', default='24,48,96')
args = parser.parse_args()

os.makedirs(os.path.join(args.out, 'figures'), exist_ok=True)
lookbacks = [int(l) for l in args.lookbacks.split(',')]
fig, axes = plt.subplots(2, len(lookbacks), figsize=(4.3 * len(lookbacks), 6), sharey=True, squeeze=False)

for row, norm in enumerate([args.prefix + 'raw', args.prefix + 'revin']):
    for col, L in enumerate(lookbacks):
        name = f'{args.data}_H{args.horizon}_{norm}_L{L}_s{args.seed}'
        path = os.path.join(args.out, 'curves', name + '.csv')
        ax = axes[row, col]
        ax.set_title(f'{norm}, lookback {L}')
        if not os.path.exists(path):
            ax.text(0.5, 0.5, 'not trained yet', ha='center')
            continue
        df = pd.read_csv(path)
        ax.plot(df['epoch'], df['train_loss'], label='train loss')
        ax.plot(df['epoch'], df['val_mse'], label='val MSE')
        best = df['val_mse'].idxmin()
        ax.axvline(df['epoch'][best], color='gray', ls='--', label='best epoch')
        ax.set_xlabel('epoch')
        if col == 0:
            ax.set_ylabel('MSE (scaled data)')
        if row == 0 and col == 0:
            ax.legend()

plt.suptitle(f'Learning curves: {args.data}, horizon {args.horizon}, seed {args.seed}')
plt.tight_layout()
out_file = os.path.join(args.out, 'figures', f'curves_{args.prefix}{args.data}_s{args.seed}.png')
plt.savefig(out_file, dpi=150)
print('saved', out_file)

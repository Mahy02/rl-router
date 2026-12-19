# Puts the 6 LSTM columns and the extra columns (no-training experts, DLinear) side by side: [n_windows, 6 + extra].
# Reads results/tables (from Kaggle), writes the merged tables to <out>/tables so final_router.py / baselines.py can use --out <out>.
import argparse
import os
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='ETTh1')
parser.add_argument('--horizon', type=int, default=24)
parser.add_argument('--seeds', default='2021,2022,2023')
parser.add_argument('--src', default='results')
parser.add_argument('--out', default='results_h24')
args = parser.parse_args()
os.makedirs(os.path.join(args.out, 'tables'), exist_ok=True)
for seed in args.seeds.split(','):
    for split in ['val', 'test']:
        for suffix in ['', '_mae']:
            base = f'{args.data}_H{args.horizon}_{split}_s{seed}'
            lstm = np.load(os.path.join(args.src, 'tables', base + suffix + '.npy'))
            ext = np.load(os.path.join(args.src, 'tables', base + '_ext' + suffix + '.npy'))
            both = np.concatenate([lstm, ext], axis=1)
            np.save(os.path.join(args.out, 'tables', base + suffix + '.npy'), both)
        print(args.data, seed, split, both.shape)

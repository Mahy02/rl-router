# How much of the headroom is real and how much is luck? Guide: step B3.
# The ideal selector ("cheater") picks the best of 6 noisy experts on every single window, so part of its gain is luck.
# Luck-free version: cut validation into blocks of B windows. In each block the expert that was best on the FIRST half
# is used on the SECOND half (it cannot have been lucky on windows it was chosen on). Compared with the best fixed expert
# on the same second halves. If this still gains, the experts really differ from regime to regime.
import argparse
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='ETTh1')
parser.add_argument('--seeds', default='2021,2022,2023')
parser.add_argument('--block', type=int, default=200)
parser.add_argument('--H', type=int, default=96)
parser.add_argument('--ext', action='store_true')      # add the 6 extra experts (score_table_ext.py): 12 columns
parser.add_argument('--spec', action='store_true')     # add the 4 specialist columns (train_specialists.py)
parser.add_argument('--control_only', action='store_true')   # with --spec: add only the clean control column (the fair comparison)
args = parser.parse_args()

for seed in args.seeds.split(','):
    t = np.load(f'results/tables/{args.data}_H96_val_s{seed}.npy')
    if args.ext:
        t = np.concatenate([t, np.load(f'results/tables/{args.data}_H96_val_s{seed}_ext.npy')], axis=1)
    if args.spec:
        sp = np.load(f'results/tables/{args.data}_H96_val_s{seed}_spec.npy')
        t = np.concatenate([t, sp[:, 3:] if args.control_only else sp], axis=1)
    t = t[args.H:]
    best_fixed = t.mean(0).argmin()
    first_half, second_half, fixed_part, ideal_part = [], [], [], []
    for s in range(0, len(t) - args.block + 1, args.block):
        b = t[s:s + args.block]
        half = args.block // 2
        pick = b[:half].mean(0).argmin()                 # chosen on the first half
        first_half.append(b[half:, pick])                # used on the second half
        fixed_part.append(b[half:, best_fixed])
        ideal_part.append(b[half:].min(1))               # the cheater on the same windows
    a, f, i = np.concatenate(first_half).mean(), np.concatenate(fixed_part).mean(), np.concatenate(ideal_part).mean()
    print(f'{args.data} seed {seed}: best fixed {f:.4f} | block rule {a:.4f} ({100 * (f - a) / f:+.1f}%) | cheater {i:.4f} ({100 * (f - i) / f:+.1f}%)')

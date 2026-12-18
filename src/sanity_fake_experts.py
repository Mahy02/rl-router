# Sanity check: can the PPO router learn at all when the experts are CLEARLY different?
# We keep the real ETTh1 validation series (so the hints are the real ones), but we build a FAKE score table:
# the data is cut into pieces, in every piece one expert is the clear winner and the others are worse by `gap`.
# No LSTM is trained. If the router wins here, the problem in the real run is that the experts are too alike.
import argparse
import os

import numpy as np
from stable_baselines3 import PPO

from data import load_data, get_borders, scale
from features import make_features
from router_env import RouterEnv, run_router
from utils import set_seed

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='ETTh1')
parser.add_argument('--seeds', default='2021,2022,2023')
parser.add_argument('--gap', type=float, default=0.5)        # the others are this much worse than the winner (0.5 = 50%)
parser.add_argument('--seg_min', type=int, default=100)
parser.add_argument('--seg_max', type=int, default=400)
parser.add_argument('--lams', default='0,0.05')
parser.add_argument('--steps', type=int, default=60000)
parser.add_argument('--gamma', type=float, default=0.9)
parser.add_argument('--out', default='results')
args = parser.parse_args()

H, ref_len = 96, 96
raw = load_data(os.path.join('data', args.data + '.csv'))
start, end = get_borders(args.data, len(raw), ref_len)
data, mean, std = scale(raw, start, end)
val_series = data[start[1]:end[1]]
real = np.load(os.path.join(args.out, 'tables', f'{args.data}_H{H}_val_s2021.npy'))
n = len(real)
base = real.mean()                                  # typical error size of the real experts

for seed in [int(s) for s in args.seeds.split(',')]:
    rng = np.random.RandomState(seed)
    # who is the winner in each piece (never the same winner twice in a row)
    winner = np.zeros(n, dtype=int)
    pos, last = 0, -1
    while pos < n:
        length = rng.randint(args.seg_min, args.seg_max + 1)
        w = rng.choice([i for i in range(6) if i != last])
        winner[pos:pos + length] = w
        pos, last = pos + length, w
    # fake errors: winner = base, others = base * (1 + gap), plus a little noise on every cell
    table = np.full((n, 6), base * (1 + args.gap))
    table[np.arange(n), winner] = base
    table = table * (1 + 0.1 * rng.randn(n, 6))
    feats = make_features(val_series, table, ref_len, H)

    cut = H + int(0.7 * (n - H))
    mu, sd = feats[H:cut].mean(0), feats[H:cut].std(0) + 1e-6
    feats = (feats - mu) / sd
    tr_feats, tr_table = feats[H:cut], table[H:cut]
    ho_feats, ho_table = feats[cut:], table[cut:]
    best = tr_table.mean(0).argmin()
    fixed, ideal = ho_table[:, best].mean(), ho_table.min(1).mean()
    random_pick = ho_table[np.arange(len(ho_table)), rng.randint(0, 6, len(ho_table))].mean()
    print(f'seed {seed} gap {args.gap} pieces {args.seg_min}-{args.seg_max}: best fixed {fixed:.4f} | random {random_pick:.4f} | ideal {ideal:.4f}')

    for lam in [float(l) for l in args.lams.split(',')]:
        set_seed(seed)
        env = RouterEnv(tr_feats, tr_table, lam, seed=seed)
        model = PPO('MlpPolicy', env, n_steps=512, batch_size=64, ent_coef=0.01, gamma=args.gamma, seed=seed, device='cpu', verbose=0)
        model.learn(total_timesteps=args.steps)
        choices = run_router(model, ho_feats, ho_table)
        mse = ho_table[np.arange(len(ho_table)), choices].mean()
        right = (choices == winner[cut:]).mean()
        switches = (choices[1:] != choices[:-1]).mean()
        print(f'   lambda {lam:<5} router {mse:.4f}  vs best fixed {100 * (fixed - mse) / fixed:+.1f}%  '
              f'gap closed {100 * (fixed - mse) / (fixed - ideal):+.0f}%  picked the true winner {100 * right:.0f}%  switches {100 * switches:.0f}%', flush=True)

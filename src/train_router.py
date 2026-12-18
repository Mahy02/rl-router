# PPO (stable-baselines3) on router_env. Guide: step D3.
# The first 70% of the VALIDATION windows train the router, the last 30% pick lambda and the checkpoint.
# The test table is never touched here.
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
parser.add_argument('--root', default='data')
parser.add_argument('--horizon', type=int, default=96)
parser.add_argument('--ref_len', type=int, default=96)
parser.add_argument('--seed', type=int, default=2021)
parser.add_argument('--lams', default='0,0.01,0.05,0.1,0.5')
parser.add_argument('--steps', type=int, default=60000)
parser.add_argument('--gamma', type=float, default=0.9)
parser.add_argument('--out', default='results')
args = parser.parse_args()

H = args.horizon
names = ['raw_L24', 'raw_L48', 'raw_L96', 'revin_L24', 'revin_L48', 'revin_L96']
os.makedirs(os.path.join(args.out, 'routers'), exist_ok=True)

# validation series (same scaling as the experts) and validation score table
raw = load_data(os.path.join(args.root, args.data + '.csv'))
start, end = get_borders(args.data, len(raw), args.ref_len)
data, mean, std = scale(raw, start, end)
val_series = data[start[1]:end[1]]
table = np.load(os.path.join(args.out, 'tables', f'{args.data}_H{H}_val_s{args.seed}.npy'))
feats = make_features(val_series, table, args.ref_len, H)

# drop the first H windows, then 70% / 30%
n = len(table)
cut = H + int(0.7 * (n - H))
# the hints have very different sizes (level ~1, slope ~0.001), so put them on the same scale
# with mean and std of the training part only
mu = feats[H:cut].mean(0)
sd = feats[H:cut].std(0) + 1e-6
feats = (feats - mu) / sd
np.savez(os.path.join(args.out, 'routers', f'{args.data}_s{args.seed}_scaler.npz'), mu=mu, sd=sd)
tr_feats, tr_table = feats[H:cut], table[H:cut]
ho_feats, ho_table = feats[cut:], table[cut:]
print(f'{args.data} seed {args.seed}: {len(tr_table)} windows to train, {len(ho_table)} to check')

# reference numbers on the 30% part
best = tr_table.mean(0).argmin()                    # best fixed expert, chosen on the 70% part
fixed = ho_table[:, best].mean()
ideal = ho_table.min(1).mean()
rng = np.random.RandomState(args.seed)
random_pick = ho_table[np.arange(len(ho_table)), rng.randint(0, 6, len(ho_table))].mean()
print(f'  best fixed ({names[best]}) {fixed:.4f} | random {random_pick:.4f} | ideal selector {ideal:.4f}')

results = []
for lam in [float(l) for l in args.lams.split(',')]:
    set_seed(args.seed)
    env = RouterEnv(tr_feats, tr_table, lam, seed=args.seed)
    model = PPO('MlpPolicy', env, n_steps=512, batch_size=64, ent_coef=0.01, gamma=args.gamma,
                seed=args.seed, device='cpu', verbose=0)
    model.learn(total_timesteps=args.steps)
    model.save(os.path.join(args.out, 'routers', f'{args.data}_s{args.seed}_lam{lam}'))

    choices = run_router(model, ho_feats, ho_table)
    mse = ho_table[np.arange(len(ho_table)), choices].mean()
    switches = (choices[1:] != choices[:-1]).mean()
    closed = 100 * (fixed - mse) / (fixed - ideal)
    share = ' '.join(f'{100 * (choices == i).mean():.0f}' for i in range(6))
    print(f'  lambda {lam:<5} router {mse:.4f}  vs best fixed {100 * (fixed - mse) / fixed:+.1f}%  '
          f'gap closed {closed:+.0f}%  switches {100 * switches:.0f}%  picks% [{share}]', flush=True)
    results.append((lam, mse, switches))

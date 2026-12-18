# PPO (stable-baselines3) on router_env. Guide: step D3.
# The first 70% of the VALIDATION windows train the router, the last 30% pick lambda and the checkpoint.
# The test table is never touched here.
import argparse
import os

import numpy as np
from stable_baselines3 import PPO

from data import load_data, get_borders, scale
from features import make_features
from add_drift import add_drift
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
# switches for the ablation (each one turns one change off)
parser.add_argument('--raw_reward', action='store_true')      # do not subtract the window's average error
parser.add_argument('--basic_feats', action='store_true')     # the first 13 hints only
parser.add_argument('--no_scale', action='store_true')        # do not put the hints on one scale
parser.add_argument('--tag', default='full')                  # name of this setting in the log
parser.add_argument('--log', default='')                      # csv file to append the results to
parser.add_argument('--out', default='results')
parser.add_argument('--seg_min', type=int, default=100)         # shortest drift piece (rows)
parser.add_argument('--seg_max', type=int, default=400)         # longest drift piece (rows)
parser.add_argument('--drift', action='store_true')   # synthetic study: use the series with fake drift (same drift as score_table.py)
args = parser.parse_args()

H = args.horizon
names = ['raw_L24', 'raw_L48', 'raw_L96', 'revin_L24', 'revin_L48', 'revin_L96']
os.makedirs(os.path.join(args.out, 'routers'), exist_ok=True)

# validation series (same scaling as the experts) and validation score table
raw = load_data(os.path.join(args.root, args.data + '.csv'))
start, end = get_borders(args.data, len(raw), args.ref_len)
data, mean, std = scale(raw, start, end)
val_series = data[start[1]:end[1]]
if args.drift:
    val_series = add_drift(val_series, 1, args.seg_min, args.seg_max)[0]
table = np.load(os.path.join(args.out, 'tables', f'{args.data}_H{H}_val_s{args.seed}.npy'))
feats = make_features(val_series, table, args.ref_len, H, basic=args.basic_feats)

# drop the first H windows, then 70% / 30%
n = len(table)
cut = H + int(0.7 * (n - H))
# the hints have very different sizes (level ~1, slope ~0.001), so put them on the same scale
# with mean and std of the training part only
mu = feats[H:cut].mean(0)
sd = feats[H:cut].std(0) + 1e-6
if args.no_scale:
    mu, sd = mu * 0, sd * 0 + 1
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
    env = RouterEnv(tr_feats, tr_table, lam, seed=args.seed, subtract_mean=not args.raw_reward)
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
    if args.log:
        with open(args.log, 'a') as f:
            f.write(f'{args.data},{args.seed},{args.tag},{lam},{mse:.5f},{fixed:.5f},{random_pick:.5f},{ideal:.5f},{switches:.4f}\n')

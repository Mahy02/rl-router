# The final run (guide step E2). The design is frozen before this is run: same 26 hints, same reward, gamma 0.9, 60000 steps.
#   1. train the PPO router on ALL validation windows (after dropping the first H), in time order
#   2. freeze it, build the hints for the TEST windows (the errors it sees are only from windows already finished)
#   3. read the test score table once and write the numbers to results/final.csv
# Run once per dataset. The experts are never run again, the router only looks up cells of the test table.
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
parser.add_argument('--seeds', default='2021,2022,2023')
parser.add_argument('--lams', default='0,0.05')
parser.add_argument('--steps', type=int, default=60000)
parser.add_argument('--gamma', type=float, default=0.9)
parser.add_argument('--out', default='results')
parser.add_argument('--seg_min', type=int, default=100)         # shortest drift piece (rows)
parser.add_argument('--seg_max', type=int, default=400)         # longest drift piece (rows)
parser.add_argument('--only', type=int, default=0)             # 1 level shifts only, 2 scale changes only, 3 ramps only, 0 mix
parser.add_argument('--drift', action='store_true')   # synthetic study: use the series with fake drift (same drift as score_table.py)
args = parser.parse_args()

H = args.horizon
os.makedirs(os.path.join(args.out, 'final_choices'), exist_ok=True)
raw = load_data(os.path.join(args.root, args.data + '.csv'))
start, end = get_borders(args.data, len(raw), args.ref_len)
data, mean, std = scale(raw, start, end)
val_series = data[start[1]:end[1]]
test_series = data[start[2]:end[2]]
if args.drift:
    val_series, test_series = add_drift(val_series, 1, args.seg_min, args.seg_max, args.only)[0], add_drift(test_series, 2, args.seg_min, args.seg_max, args.only)[0]


def load_table(split, seed, mae=False):
    f = f'{args.data}_H{H}_{split}_s{seed}' + ('_mae' if mae else '') + '.npy'
    return np.load(os.path.join(args.out, 'tables', f))


log = os.path.join(args.out, 'final.csv')
if not os.path.exists(log):
    open(log, 'w').write('data,seed,lambda,router_mse,router_mae,switches\n')

for seed in [int(s) for s in args.seeds.split(',')]:
    val_table = load_table('val', seed)
    val_feats = make_features(val_series, val_table, args.ref_len, H)
    mu = val_feats[H:].mean(0)
    sd = val_feats[H:].std(0) + 1e-6
    tr_feats, tr_table = (val_feats[H:] - mu) / sd, val_table[H:]

    test_table = load_table('test', seed)
    try:
        test_mae = load_table('test', seed, mae=True)
    except FileNotFoundError:                 # the MAE table is not here yet: report MSE only
        test_mae = np.full_like(test_table, np.nan)
    test_feats = (make_features(test_series, test_table, args.ref_len, H) - mu) / sd
    te_feats, te_table, te_mae = test_feats[H:], test_table[H:], test_mae[H:]
    idx = np.arange(len(te_table))

    for lam in [float(l) for l in args.lams.split(',')]:
        set_seed(seed)
        env = RouterEnv(tr_feats, tr_table, lam, seed=seed)
        model = PPO('MlpPolicy', env, n_steps=512, batch_size=64, ent_coef=0.01, gamma=args.gamma,
                    seed=seed, device='cpu', verbose=0)
        model.learn(total_timesteps=args.steps)
        model.save(os.path.join(args.out, 'routers', f'{args.data}_s{seed}_final_lam{lam}'))
        choices = run_router(model, te_feats, te_table)
        np.save(os.path.join(args.out, 'final_choices', f'{args.data}_s{seed}_lam{lam}.npy'), choices)
        mse, mae = te_table[idx, choices].mean(), te_mae[idx, choices].mean()
        sw = (choices[1:] != choices[:-1]).mean()
        with open(log, 'a') as f:
            f.write(f'{args.data},{seed},{lam},{mse:.5f},{mae:.5f},{sw:.4f}\n')
        print(f'{args.data} seed {seed} lambda {lam}: test MSE {mse:.4f}  MAE {mae:.4f}  switches {100 * sw:.0f}%', flush=True)

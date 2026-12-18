# Try: more training data for the router by adding copies of the validation set with fake drift. Guide: step F3.
# Fit part  = first 70% of validation (clean) + the first 70% of K drifted copies of it
# Check part = last 30% of the clean validation (the test table is not touched)
# Needs the score tables of the copies: score_table.py --drift --only_val --drift_seed 10c --out results_aug/c<c>
import argparse
import os

import numpy as np
from sklearn.ensemble import RandomForestRegressor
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
parser.add_argument('--copies', type=int, default=8)
parser.add_argument('--lams', default='0,0.05')
parser.add_argument('--steps', type=int, default=60000)
parser.add_argument('--gamma', type=float, default=0.9)
parser.add_argument('--log', default='results_aug/aug.csv')
args = parser.parse_args()

H = args.horizon
raw = load_data(os.path.join(args.root, args.data + '.csv'))
start, end = get_borders(args.data, len(raw), args.ref_len)
data, mean, std = scale(raw, start, end)
clean_series = data[start[1]:end[1]]
clean_table = np.load(f'results/tables/{args.data}_H{H}_val_s{args.seed}.npy')
n = len(clean_table)
cut = H + int(0.7 * (n - H))

# fit parts: clean first, then the copies (hints are made inside each copy, so no hints cross a copy border)
fit_feats = [make_features(clean_series, clean_table, args.ref_len, H)[H:cut]]
fit_tables = [clean_table[H:cut]]
for c in range(1, args.copies + 1):
    series = add_drift(clean_series, 100 + c)[0]
    table = np.load(f'results_aug/c{c}/tables/{args.data}_H{H}_val_s{args.seed}.npy')
    fit_feats.append(make_features(series, table, args.ref_len, H)[H:cut])
    fit_tables.append(table[H:cut])
check_feats = make_features(clean_series, clean_table, args.ref_len, H)[cut:]
check_table = clean_table[cut:]

all_feats = np.concatenate(fit_feats)
all_table = np.concatenate(fit_tables)
mu, sd = all_feats.mean(0), all_feats.std(0) + 1e-6
all_feats, check_feats = (all_feats - mu) / sd, (check_feats - mu) / sd
print(f'{args.data} seed {args.seed}: {len(all_table)} windows to train ({args.copies + 1} copies), {len(check_table)} to check')

best = clean_table[H:cut].mean(0).argmin()           # best fixed, chosen on the clean 70%
fixed = check_table[:, best].mean()
idx = np.arange(len(check_table))
if not os.path.exists(args.log):
    open(args.log, 'w').write('data,seed,method,lambda,mse,best_fixed,ideal\n')
ideal = check_table.min(1).mean()


def write(method, lam, mse):
    with open(args.log, 'a') as f:
        f.write(f'{args.data},{args.seed},{method},{lam},{mse:.5f},{fixed:.5f},{ideal:.5f}\n')
    print(f'  {method:<10} lambda {lam:<5} {mse:.4f}  vs best fixed {100 * (fixed - mse) / fixed:+.1f}%', flush=True)


forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=20, n_jobs=2, random_state=args.seed)
forest.fit(all_feats, all_table / all_table.mean(1, keepdims=True))
write('supervised', 0, check_table[idx, forest.predict(check_feats).argmin(1)].mean())

for lam in [float(l) for l in args.lams.split(',')]:
    set_seed(args.seed)
    env = RouterEnv(all_feats, all_table, lam, seed=args.seed)
    model = PPO('MlpPolicy', env, n_steps=512, batch_size=64, ent_coef=0.01, gamma=args.gamma,
                seed=args.seed, device='cpu', verbose=0)
    model.learn(total_timesteps=args.steps)
    choices = run_router(model, check_feats, check_table)
    write('ppo', lam, check_table[idx, choices].mean())

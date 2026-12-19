# Which hints does the router need? Which PPO setting? Validation only, test is never read. Guide: step H2.
# Same split as train_router.py: first 70% of the validation windows train the router, the last 30% check it.
# Hint sets (columns of the 26 numbers from features.py):
#   all        : everything (the frozen design)
#   fresh      : only the 6 errors of window t-96 ("who was better 96 steps ago")
#   fresh24    : fresh + the same errors averaged over the last 24 windows
#   fresh_drift: fresh + the 7 drift numbers
#   drift_only : only the 7 drift numbers (no error history at all)
# Compared: PPO with discount 0.9 (frozen design) and discount 0 (contextual bandit), the supervised forest,
# and the simple rule "use who was best on average over the last k known windows".
# Result: mean % better than the best fixed expert chosen on the 70% part (plus = better).
import argparse
import os

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from stable_baselines3 import PPO

from data import load_data, get_borders, scale
from features import make_features
from router_env import RouterEnv, run_router
from utils import set_seed

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='ETTh1')
parser.add_argument('--seeds', default='2021,2022,2023')
parser.add_argument('--steps', type=int, default=60000)
parser.add_argument('--sets', default='all,fresh,fresh24,fresh_drift,drift_only')
parser.add_argument('--gammas', default='0.9,0')
parser.add_argument('--out', default='results')
parser.add_argument('--log', default='results/hint_test.csv')
args = parser.parse_args()

H, REF = 96, 96
cols = {'all': list(range(26)), 'fresh': list(range(7, 13)), 'fresh24': list(range(7, 19)),
        'fresh_drift': list(range(0, 13)), 'drift_only': list(range(0, 7))}

raw = load_data(os.path.join('data', args.data + '.csv'))
start, end = get_borders(args.data, len(raw), REF)
data, mean, std = scale(raw, start, end)
val_series = data[start[1]:end[1]]
if not os.path.exists(args.log):
    open(args.log, 'w').write('data,seed,method,hints,gamma,pct_vs_best_fixed\n')


def save(seed, method, hints, gamma, pct):
    with open(args.log, 'a') as f:
        f.write(f'{args.data},{seed},{method},{hints},{gamma},{pct:.2f}\n')
    print(f'{args.data} seed {seed} {method:10s} hints {hints:12s} gamma {gamma}: {pct:+.1f}%', flush=True)


for seed in [int(s) for s in args.seeds.split(',')]:
    table = np.load(os.path.join(args.out, 'tables', f'{args.data}_H{H}_val_s{seed}.npy'))
    feats = make_features(val_series, table, REF, H)
    n = len(table)
    cut = H + int(0.7 * (n - H))
    mu, sd = feats[H:cut].mean(0), feats[H:cut].std(0) + 1e-6
    feats = (feats - mu) / sd
    tr_table, ho_table = table[H:cut], table[cut:]
    best = tr_table.mean(0).argmin()
    fixed = ho_table[:, best].mean()
    pct = lambda m: 100 * (fixed - m) / fixed

    # the simple rule: who was best on average over the last k windows whose result is already known (window t-96 and before)
    for k in [30]:
        ch = np.array([table[max(0, i - H - k + 1):i - H + 1].mean(0).argmin() for i in range(cut, n)])
        save(seed, 'rule_k%d' % k, '-', '-', pct(ho_table[np.arange(len(ho_table)), ch].mean()))

    for name in args.sets.split(','):
        c = cols[name]
        tr_f, ho_f = feats[H:cut][:, c], feats[cut:][:, c]
        # supervised forest: predicts the relative error of every expert, picks the smallest
        rel = tr_table / tr_table.mean(1, keepdims=True)
        rf = RandomForestRegressor(100, min_samples_leaf=20, random_state=seed, n_jobs=1).fit(tr_f, rel)
        ch = rf.predict(ho_f).argmin(1)
        save(seed, 'supervised', name, '-', pct(ho_table[np.arange(len(ho_table)), ch].mean()))
        for g in [float(x) for x in args.gammas.split(',')]:
            set_seed(seed)
            env = RouterEnv(tr_f, tr_table, 0.0, seed=seed)
            model = PPO('MlpPolicy', env, n_steps=512, batch_size=64, ent_coef=0.01, gamma=g, seed=seed, device='cpu', verbose=0)
            model.learn(total_timesteps=args.steps)
            ch = run_router(model, ho_f, ho_table)
            save(seed, 'ppo', name, g, pct(ho_table[np.arange(len(ho_table)), ch].mean()))

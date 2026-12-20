# Extra analysis after the main test (disclosed as an extension): is the difference to the best single expert real or noise?
# Also adds two classic "expert advice" baselines that only need the error tables:
#   hedge      : exponential weights over the known past errors (window t-96 and before), pick the expert with the biggest weight
#   fixedshare : same, but every step a little weight is shared with all experts so it can switch faster
# Their two settings (eta, share) are chosen on the VALIDATION table only. Test tables are read once, as before.
# Confidence intervals: moving-block bootstrap over the test windows (block = 100 windows), same blocks for every seed,
# gain = % better than the best single expert chosen on validation, averaged over the 3 seeds.
import argparse
import os
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from data import load_data, get_borders, scale
from features import make_features

parser = argparse.ArgumentParser()
parser.add_argument('--datasets', default='ETTh1,ETTh2,ETTm1,ETTm2,weather,electricity32,traffic32,exchange_rate')
parser.add_argument('--seeds', default='2021,2022,2023')
parser.add_argument('--block', type=int, default=100)
parser.add_argument('--boots', type=int, default=2000)
parser.add_argument('--out', default='results')
parser.add_argument('--horizon', type=int, default=96)     # 24 for the short-horizon study (tables in results_h24)
args = parser.parse_args()
H = args.horizon


def known_error(table, w, k=None):
    return table[:w - H + 1]


def expert_advice(table, eta, share, fallback):
    # weights are updated with the loss of window t-96 (relative to that window's average error), choice for window t
    n, m = table.shape
    rel = table / table.mean(1, keepdims=True)
    w = np.ones(m) / m
    choice = np.full(n, fallback)
    for t in range(H, n):
        w = w * np.exp(-eta * rel[t - H])
        w = (1 - share) * w / w.sum() + share / m
        choice[t] = w.argmax()
    return choice


def rule_k(table, fallback, k=30):
    choice = np.full(len(table), fallback)
    for w in range(H, len(table)):
        choice[w] = table[max(0, w - H - k + 1):w - H + 1].mean(0).argmin()
    return choice


def bootstrap(per_seed, block, boots, rng):
    # per_seed: list of (best_fixed_err[n], method_err[n]); returns mean gain % and 95% interval
    n = len(per_seed[0][0])
    nb = int(np.ceil(n / block))
    gains = []
    for _ in range(boots):
        starts = rng.randint(0, n - block + 1, nb)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        g = [100 * (b[idx].mean() - m[idx].mean()) / b[idx].mean() for b, m in per_seed]
        gains.append(np.mean(g))
    lo, hi = np.percentile(gains, [2.5, 97.5])
    point = np.mean([100 * (b.mean() - m.mean()) / b.mean() for b, m in per_seed])
    return point, lo, hi


rng = np.random.RandomState(0)
rows = []
usage = []
mae_gain = {}                                                   # same picks, scored with MAE (no interval)
mae_abs = {}
for data_name in args.datasets.split(','):
    raw = load_data(os.path.join('data', data_name + '.csv'))
    start, end = get_borders(data_name, len(raw), 96)
    data, mean, std = scale(raw, start, end)
    series = {'val': data[start[1]:end[1]], 'test': data[start[2]:end[2]]}
    errs = {}                                                   # method -> list over seeds of (best_fixed errors, method errors)
    for seed in [int(s) for s in args.seeds.split(',')]:
        val = np.load(f'{args.out}/tables/{data_name}_H{H}_val_s{seed}.npy')
        test = np.load(f'{args.out}/tables/{data_name}_H{H}_test_s{seed}.npy')
        v, te = val[H:], test[H:]
        idx = np.arange(len(te))
        best = v.mean(0).argmin()
        picks = {'best_fixed': np.full(len(te), best)}
        for lam in ['0.0', '0.05']:
            picks['ppo_lam' + lam] = np.load(f'{args.out}/final_choices/{data_name}_s{seed}_lam{lam}.npy')
        picks['rule_k30'] = rule_k(te, best)
        # hedge / fixed share: choose eta and share on validation only
        grid = [(e, s) for e in [0.5, 2, 8] for s in [0.0, 0.01, 0.1]]
        score = {g: v[np.arange(len(v)), expert_advice(v, g[0], g[1], best)].mean() for g in grid}
        pick_h = min([g for g in grid if g[1] == 0.0], key=score.get)
        pick_f = min([g for g in grid if g[1] > 0.0], key=score.get)
        picks['hedge'] = expert_advice(te, pick_h[0], 0.0, best)
        picks['fixedshare'] = expert_advice(te, pick_f[0], pick_f[1], best)
        # supervised forest (same as baselines.py)
        vf = make_features(series['val'], val, 96, H)
        tf = make_features(series['test'], test, 96, H)
        forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=20, n_jobs=2, random_state=seed)
        forest.fit(vf[H:], v / v.mean(1, keepdims=True))
        picks['supervised'] = forest.predict(tf[H:]).argmin(1)
        for m in ['ppo_lam0.0', 'supervised', 'hedge']:
            usage.append((data_name, seed, m, np.bincount(picks[m], minlength=te.shape[1]) / len(te), best))
        mae_te = np.load(f'{args.out}/tables/{data_name}_H{H}_test_s{seed}_mae.npy')[H:]
        for m, c in picks.items():
            mae_gain.setdefault((data_name, m), []).append(100 * (mae_te[idx, picks['best_fixed']].mean() - mae_te[idx, c].mean()) / mae_te[idx, picks['best_fixed']].mean())
            mae_abs.setdefault(data_name, []).append(mae_te[idx, picks['best_fixed']].mean())
        mae_gain.setdefault((data_name, 'random'), []).append(100 * (mae_te[idx, picks['best_fixed']].mean() - mae_te.mean(1).mean()) / mae_te[idx, picks['best_fixed']].mean())
        for m, c in picks.items():
            errs.setdefault(m, []).append((te[idx, picks['best_fixed']], te[idx, c]))
        errs.setdefault('random', []).append((te[idx, picks['best_fixed']], te.mean(1)))
    for m, per_seed in errs.items():
        if m == 'best_fixed':
            continue
        p, lo, hi = bootstrap(per_seed, args.block, args.boots, rng)
        rows.append((data_name, m, p, lo, hi))
        print(f'{data_name:14s} {m:12s} {p:+6.1f}%   95% interval [{lo:+.1f}, {hi:+.1f}]', flush=True)

with open(os.path.join(args.out, 'significance.csv'), 'w') as f:
    f.write('data,method,gain_pct,lo,hi\n')
    for r in rows:
        f.write(f'{r[0]},{r[1]},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f}\n')

# how often each expert was picked (share of test windows), mean over seeds; column = expert number in the score table
with open(os.path.join(args.out, 'usage.csv'), 'w') as f:
    f.write('data,method,expert,share,share_of_best_fixed_choice\n')
    for d in sorted(set(u[0] for u in usage)):
        for m in ['ppo_lam0.0', 'supervised', 'hedge']:
            sh = np.mean([u[3] for u in usage if u[0] == d and u[2] == m], axis=0)
            for j, v in enumerate(sh):
                f.write(f'{d},{m},{j},{v:.4f},\n')

with open(os.path.join(args.out, 'significance_mae.csv'), 'w') as f:
    f.write('data,method,mae_gain_pct\n')
    for (d, m), g in mae_gain.items():
        f.write(f'{d},{m},{np.mean(g):.2f}\n')

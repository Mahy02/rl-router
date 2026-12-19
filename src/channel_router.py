# Extension (designed after the main test): one router PER CHANNEL. Each channel has its own score table (windows x 6 experts)
# and its own hints, the PPO router picks one of the 6 experts for that channel in every window.
# Trained on all validation windows, test read once. Experts are not rerun at test time except the one-time scoring below.
# Compared on the same test windows: best single expert for all channels (frozen baseline), best fixed expert per channel,
# supervised forest, simple rule "best on the last 30 known windows", random, ideal. Numbers = mean over the channels.
import argparse
import os
import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from stable_baselines3 import PPO
from data import load_data, get_borders, scale
from features import make_features
from models import build_model
from router_env import RouterEnv, run_router
from utils import set_seed

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='ETTh1')
parser.add_argument('--root', default='data')
parser.add_argument('--seed', type=int, default=2021)
parser.add_argument('--lams', default='0,0.05')
parser.add_argument('--steps', type=int, default=60000)
parser.add_argument('--no_ppo', action='store_true')      # skip the PPO routers (too slow for datasets with 21-32 channels)
parser.add_argument('--out', default='results')
args = parser.parse_args()
H, REF = 96, 96
raw = load_data(os.path.join(args.root, args.data + '.csv'))
C = raw.shape[1]
start, end = get_borders(args.data, len(raw), REF)
data, mean, std = scale(raw, start, end)
series = {'val': data[start[1]:end[1]], 'test': data[start[2]:end[2]]}
combos = [(n, L) for n in ['raw', 'revin'] for L in [24, 48, 96]]


def channel_table(split):
    # errors of the 6 experts for every window and channel: [windows, 6, C]
    path = os.path.join(args.out, 'tables', f'{args.data}_H{H}_{split}_s{args.seed}_channels.npy')
    if os.path.exists(path):
        return np.load(path)
    s = torch.tensor(series[split])
    n_win = len(s) - REF - H + 1
    cols = []
    for norm, L in combos:
        model = build_model(norm, C, L, H, 128)
        model.load_state_dict(torch.load(f'{args.out}/checkpoints/{args.data}_H{H}_{norm}_L{L}_s{args.seed}.pt', map_location='cpu'))
        model.eval()
        errs = []
        with torch.no_grad():
            for b in range(0, n_win, 256):
                idx = torch.arange(b, min(b + 256, n_win))
                st = idx[:, None] + REF - L
                x, y = s[st + torch.arange(L)], s[st + L + torch.arange(H)]
                errs.append(((model(x) - y) ** 2).mean(dim=1))
        cols.append(torch.cat(errs).numpy())
    t = np.stack(cols, axis=1)
    np.save(path, t)
    return t


def rule_last_k(table, fallback, k=30):
    # expert with the lowest average error over the last k windows whose result is known (window t-96 and before)
    choice = np.full(len(table), fallback)
    for w in range(H, len(table)):
        choice[w] = table[max(0, w - H - k + 1):w - H + 1].mean(0).argmin()
    return choice


def hedge(table, eta, fallback):
    # exponential weights over the relative errors of finished windows (t-96 and before), pick the biggest weight
    rel = table / table.mean(1, keepdims=True)
    w = np.ones(table.shape[1]) / table.shape[1]
    choice = np.full(len(table), fallback)
    for t in range(H, len(table)):
        w = w * np.exp(-eta * rel[t - H])
        w = w / w.sum()
        choice[t] = w.argmax()
    return choice


val_t, test_t = channel_table('val'), channel_table('test')
out = []                                   # (channel, method, test mse)
best_all = val_t[H:].mean(2).mean(0).argmin()
te = test_t[H:]
for c in range(C):
    vs, ts = series['val'][:, [c]], series['test'][:, [c]]
    vtab, ttab = val_t[:, :, c], test_t[:, :, c]
    vf = make_features(vs, vtab, REF, H)
    mu, sd = vf[H:].mean(0), vf[H:].std(0) + 1e-6
    tr_feats, tr_table = (vf[H:] - mu) / sd, vtab[H:]
    te_feats = (make_features(ts, ttab, REF, H) - mu) / sd
    te_feats, te_table = te_feats[H:], ttab[H:]
    idx = np.arange(len(te_table))
    fixed_c = tr_table.mean(0).argmin()
    picks = {'best_single_all': np.full(len(te_table), best_all),
             'fixed_per_channel': np.full(len(te_table), fixed_c),
             'rule_k30': rule_last_k(te_table, fixed_c),
             'ideal': te_table.argmin(1)}
    forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=20, n_jobs=1, random_state=args.seed)
    forest.fit(tr_feats, tr_table / tr_table.mean(1, keepdims=True))
    picks['supervised'] = forest.predict(te_feats).argmin(1)
    best_eta = min([0.5, 2, 8], key=lambda e: tr_table[np.arange(len(tr_table)), hedge(tr_table, e, fixed_c)].mean())   # eta on validation
    picks['hedge'] = hedge(te_table, best_eta, fixed_c)
    for lam in ([] if args.no_ppo else [float(l) for l in args.lams.split(',')]):
        set_seed(args.seed)
        env = RouterEnv(tr_feats, tr_table, lam, seed=args.seed)
        model = PPO('MlpPolicy', env, n_steps=512, batch_size=64, ent_coef=0.01, gamma=0.9, seed=args.seed, device='cpu', verbose=0)
        model.learn(total_timesteps=args.steps)
        picks[f'ppo_lam{lam}'] = run_router(model, te_feats, te_table)
    for m, ch in picks.items():
        out.append((c, m, te_table[idx, ch].mean(), (ch[1:] != ch[:-1]).mean()))
    out.append((c, 'random', te_table.mean(), 5 / 6))
    print('channel', c, 'done', flush=True)

os.makedirs('results_ch', exist_ok=True)
with open(f'results_ch/{args.data}_s{args.seed}.csv', 'w') as f:
    f.write('data,seed,channel,method,test_mse,switches\n')
    for c, m, mse, sw in out:
        f.write(f'{args.data},{args.seed},{c},{m},{mse:.5f},{sw:.4f}\n')
print('saved')

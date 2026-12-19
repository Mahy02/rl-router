# Controlled test of two suspected causes (extension, FAKE score table, no LSTM, no real data):
#   (1) feedback delay: the router only knows how an expert did D windows ago (D = 96 like our real setup, 24, or 1)
#   (2) number of independent pieces: the more pieces (each with one clear winner), the more the router can learn from
# Fake table as in sanity_fake_experts.py (winner in every piece, others 50% worse, 10% noise), pieces of 100-400 windows.
# Hints = only the error history (19 numbers: who was better D windows ago, averaged over 24 and 96 windows, error level),
# so the drift numbers cannot act as a clock. Everything is measured on the last 30% of the windows (the router never trains there).
# gap closed = how much of the way from "best fixed expert" to "ideal" a method gets (0% = no better than fixed, 100% = ideal).
import argparse
import os
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from stable_baselines3 import PPO
from features import rolling_mean
from router_env import RouterEnv, run_router
from utils import set_seed

parser = argparse.ArgumentParser()
parser.add_argument('--mults', default='1,4')                  # table length = 2689 windows x this (about 11 pieces per x1)
parser.add_argument('--delays', default='96,24,1')
parser.add_argument('--seeds', default='2021,2022,2023')
parser.add_argument('--steps', type=int, default=60000)
parser.add_argument('--gap', type=float, default=0.5)
parser.add_argument('--out', default='results')
args = parser.parse_args()
N1, H0 = 2689, 96


def history_hints(table, D):
    n = len(table)
    past = np.zeros_like(table)
    past[D:] = table[:n - D]                                    # errors of window t - D
    level = past.mean(1, keepdims=True)
    rel_last = past / (level + 1e-8)
    avg24, avg96 = rolling_mean(past, 24), rolling_mean(past, 96)
    rel24 = avg24 / (avg24.mean(1, keepdims=True) + 1e-8)
    rel96 = avg96 / (avg96.mean(1, keepdims=True) + 1e-8)
    return np.concatenate([rel_last, rel24, rel96, level], axis=1).astype(np.float32), past


log = os.path.join(args.out, 'delay_pieces.csv')
if not os.path.exists(log):
    open(log, 'w').write('mult,delay,steps,seed,fixed,ideal,ppo_closed,ppo_right,rule_closed,forest_closed\n')
for mult in [int(m) for m in args.mults.split(',')]:
    n = N1 * mult
    for D in [int(d) for d in args.delays.split(',')]:
        for seed in [int(s) for s in args.seeds.split(',')]:
            rng = np.random.RandomState(seed)
            winner = np.zeros(n, dtype=int)
            pos, last = 0, -1
            while pos < n:
                length = rng.randint(100, 401)
                w = rng.choice([i for i in range(6) if i != last])
                winner[pos:pos + length] = w
                pos, last = pos + length, w
            table = np.full((n, 6), 0.7 * (1 + args.gap))
            table[np.arange(n), winner] = 0.7
            table = table * (1 + 0.1 * rng.randn(n, 6))
            feats, past = history_hints(table, D)
            cut = H0 + int(0.7 * (n - H0))
            mu, sd = feats[H0:cut].mean(0), feats[H0:cut].std(0) + 1e-6
            feats = (feats - mu) / sd
            tr_f, tr_t, ho_f, ho_t = feats[H0:cut], table[H0:cut], feats[cut:], table[cut:]
            fixed, ideal = ho_t[:, tr_t.mean(0).argmin()].mean(), ho_t.min(1).mean()
            closed = lambda m: 100 * (fixed - m) / (fixed - ideal)
            idx = np.arange(len(ho_t))
            # the trivial rule: use the expert that was best D windows ago
            rule = ho_t[idx, past[cut:].argmin(1)].mean()
            forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=20, n_jobs=1, random_state=seed)
            forest.fit(tr_f, tr_t / tr_t.mean(1, keepdims=True))
            f_mse = ho_t[idx, forest.predict(ho_f).argmin(1)].mean()
            set_seed(seed)
            env = RouterEnv(tr_f, tr_t, 0.0, seed=seed)
            model = PPO('MlpPolicy', env, n_steps=512, batch_size=64, ent_coef=0.01, gamma=0.9, seed=seed, device='cpu', verbose=0)
            model.learn(total_timesteps=args.steps)
            ch = run_router(model, ho_f, ho_t)
            p_mse, right = ho_t[idx, ch].mean(), (ch == winner[cut:]).mean()
            open(log, 'a').write(f'{mult},{D},{args.steps},{seed},{fixed:.4f},{ideal:.4f},{closed(p_mse):.1f},{100 * right:.0f},{closed(rule):.1f},{closed(f_mse):.1f}\n')
            print(f'x{mult} ({n // 250} pieces) delay {D:>2} steps {args.steps} seed {seed}: gap closed PPO {closed(p_mse):+.0f}% '
                  f'(true winner {100 * right:.0f}%) | forest {closed(f_mse):+.0f}% | trivial rule {closed(rule):+.0f}%', flush=True)

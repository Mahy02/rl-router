# Collects the extension results (average / weighted mix, per-channel routers, synthetic drift by kind) into tables.
# Everything is read from csv files written by the other scripts. Gains are % better than the best single expert (plus = better).
import glob
import os
import numpy as np
import pandas as pd

DATA = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'weather', 'electricity32', 'traffic32', 'exchange_rate']
out = []

# 1) average and weighted mix of the 6 forecasts
rows = []
for d in DATA:
    f = f'results/avg_{d}.csv'
    if not os.path.exists(f):
        continue
    a = pd.read_csv(f)
    bf, av, wt = a.best_single_mse.mean(), a.average_mse.mean(), a.weighted_mse.mean()
    rows.append((d, bf, 100 * (bf - av) / bf, 100 * (bf - wt) / bf,
                 100 * (a.best_single_mae.mean() - a.average_mae.mean()) / a.best_single_mae.mean(),
                 100 * (a.best_single_mae.mean() - a.weighted_mae.mean()) / a.best_single_mae.mean()))
t1 = pd.DataFrame(rows, columns=['data', 'best_single_mse', 'average_%', 'weighted_%', 'average_mae_%', 'weighted_mae_%'])
out.append('## Average and weighted mix of the 6 forecasts (test, mean over 3 seeds)\n' + t1.round(2).to_string(index=False) +
           f'\nmean over datasets: average {t1["average_%"].mean():+.2f}%, weighted {t1["weighted_%"].mean():+.2f}%')

# 2) per-channel methods
rows = []
for d in DATA:
    fs = glob.glob(f'results_ch/{d}_s*.csv')
    if not fs:
        continue
    c = pd.concat([pd.read_csv(f) for f in fs])
    m = c.groupby(['seed', 'method']).test_mse.mean().unstack()
    g = 100 * (1 - m.div(m['best_single_all'], axis=0))
    r = {'data': d, 'n_seeds': len(fs), 'best_single_mse': m['best_single_all'].mean()}
    for k in ['fixed_per_channel', 'rule_k30', 'hedge', 'supervised', 'ppo_lam0.0', 'random', 'ideal']:
        if k in g:
            r[k] = g[k].mean()
    rows.append(r)
t2 = pd.DataFrame(rows)
out.append('## One router (or fixed expert) per channel, test, % vs best single expert for all channels\n' + t2.round(2).to_string(index=False))

# 3) synthetic drift by kind
rows = []
for d in DATA:
    for k in ['level', 'scale', 'ramp', 'mix']:
        folder = f'results_syn/{k}' if d == 'ETTh1' else f'results_syn/{d}_{k}'
        if not (os.path.exists(f'{folder}/baselines.csv') and os.path.exists(f'{folder}/final.csv')):
            continue
        b = pd.read_csv(f'{folder}/baselines.csv'); f = pd.read_csv(f'{folder}/final.csv')
        m = b.groupby('method').mse.mean(); bf = m['best_fixed']
        p = f.groupby('lambda').router_mse.mean()
        r = {'data': d, 'kind': k, 'best_single_mse': bf}
        for n in ['hand_rule', 'supervised', 'random', 'ideal']:
            r[n] = 100 * (bf - m[n]) / bf
        r['ppo_lam0'] = 100 * (bf - p[0.0]) / bf
        r['ppo_lam0.05'] = 100 * (bf - p[0.05]) / bf
        rows.append(r)
t3 = pd.DataFrame(rows)
out.append('## Synthetic drift by kind (extension), test, % vs best single expert\n' + (t3.round(2).to_string(index=False) if len(t3) else '(none yet)'))
text = '\n\n'.join(out)
print(text)
open('results/extensions_summary.txt', 'w').write(text + '\n')

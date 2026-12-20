# Builds the tables and figures for the paper from the saved result files (nothing is trained here).
# Gain = % better than the best single expert chosen on validation (plus = better), mean over the 3 seeds, test set.
# Run:  python src/make_paper_tables.py          -> results/paper/*.csv, *.md, *.png
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = 'results/paper'
os.makedirs(out, exist_ok=True)
methods = ['hand_rule', 'supervised', 'ppo_lam0.0', 'ppo_lam0.05', 'hedge', 'ideal', 'random']
label = {'hand_rule': 'hand rule', 'supervised': 'supervised', 'ppo_lam0.0': 'PPO lam 0', 'ppo_lam0.05': 'PPO lam 0.05',
         'hedge': 'Hedge*', 'ideal': 'ideal (oracle)', 'random': 'random'}


def gains(folder, metric):
    # one table: rows = datasets, columns = methods, values = % gain over best fixed (metric = mse or mae)
    b = pd.read_csv(f'{folder}/baselines.csv')
    b = b[b['mode'] == 'test'][['data', 'seed', 'method', metric]].rename(columns={metric: 'v'})
    f = pd.read_csv(f'{folder}/final.csv')
    f['method'] = 'ppo_lam' + f['lambda'].astype(str)
    f = f.rename(columns={'router_' + metric: 'v'})[['data', 'seed', 'method', 'v']]
    a = pd.concat([b, f])
    m = a.groupby(['data', 'method']).v.mean().unstack()
    g = (1 - m.div(m['best_fixed'], axis=0)) * 100
    g['best_fixed_abs'] = m['best_fixed']
    return g


def one_horizon(folder, name, datasets):
    mse, mae = gains(folder, 'mse'), gains(folder, 'mae')
    sig = pd.read_csv(f'{folder}/significance.csv')
    if os.path.exists(f'{folder}/significance_mae.csv'):
        sm = pd.read_csv(f'{folder}/significance_mae.csv').pivot(index='data', columns='method', values='mae_gain_pct')
        for m in ['supervised', 'ppo_lam0.0', 'ppo_lam0.05', 'random']:
            mae[m] = mae[m].fillna(sm[m])            # datasets where the old runs did not save MAE: same picks, scored with MAE
        mae['hedge'] = sm['hedge']
    hedge = sig[sig.method == 'hedge'].set_index('data')
    rows = []
    for d in datasets:
        if d not in mse.index:
            continue
        r = {'dataset': d, 'best_single_MSE': mse.loc[d, 'best_fixed_abs'], 'best_single_MAE': mae.loc[d, 'best_fixed_abs']}
        for m in methods:
            if m == 'hedge':
                r['hedge_MSE'] = hedge.gain_pct.get(d, np.nan)
                r['hedge_MAE'] = mae.loc[d, 'hedge'] if 'hedge' in mae else np.nan
            else:
                r[m + '_MSE'] = mse.loc[d, m]
                r[m + '_MAE'] = mae.loc[d, m]
        rows.append(r)
    t = pd.DataFrame(rows).set_index('dataset')
    t.loc['mean'] = t.mean()
    t.round(4).to_csv(f'{out}/table_{name}.csv')
    with open(f'{out}/table_{name}.md', 'w') as f:
        f.write(t.round(1).to_markdown(floatfmt='.1f'))
    return t, sig


def bars(sig, name, datasets, title):
    # PPO, supervised and Hedge with 95% intervals (block bootstrap), one group per dataset
    show = [('ppo_lam0.0', 'PPO lam 0'), ('supervised', 'supervised'), ('hedge', 'Hedge*')]
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.25
    for i, (m, lab) in enumerate(show):
        s = sig[sig.method == m].set_index('data').reindex(datasets)
        x = np.arange(len(datasets)) + (i - 1) * w
        ax.bar(x, s.gain_pct, w, label=lab, yerr=[s.gain_pct - s.lo, s.hi - s.gain_pct], capsize=2)
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xticks(np.arange(len(datasets)))
    ax.set_xticklabels(datasets, rotation=20)
    ax.set_ylabel('% better than best single expert')
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{out}/fig_{name}.png', dpi=150)
    plt.close(fig)


d96 = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'weather', 'electricity32', 'traffic32', 'exchange_rate']
d24 = ['ETTh1', 'ETTh2', 'exchange_rate', 'electricity32', 'traffic32']
t96, s96 = one_horizon('results', 'h96', d96)
bars(s96, 'gain_h96', d96, 'Horizon 96: gain over the best single expert (test, 95% interval)')
if os.path.exists('results_h24/significance.csv'):
    t24, s24 = one_horizon('results_h24', 'h24', d24)
    bars(s24, 'gain_h24', d24, 'Horizon 24, 12 experts: gain over the best single expert (test, 95% interval)')
    # which experts the PPO router picked (horizon 24)
    u = pd.read_csv('results_h24/usage.csv')
    names = ['raw24', 'raw48', 'raw96', 'rev24', 'rev48', 'rev96', 'last', 'snaive', 'trend', 'fft', 'dlin_raw', 'dlin_rev']
    heat = u[u.method == 'ppo_lam0.0'].pivot(index='data', columns='expert', values='share').reindex(d24)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    im = ax.imshow(heat.values, cmap='Blues', vmin=0, vmax=0.6)
    ax.set_xticks(range(12))
    ax.set_xticklabels(names, rotation=45)
    ax.set_yticks(range(len(d24)))
    ax.set_yticklabels(d24)
    for i in range(heat.shape[0]):
        for j in range(12):
            ax.text(j, i, f'{heat.values[i, j]:.2f}', ha='center', va='center', fontsize=7)
    ax.set_title('Share of test windows where the PPO router picked each expert (horizon 24)')
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(f'{out}/fig_usage_h24.png', dpi=150)
    plt.close(fig)

# delay and number of pieces on the fake table
if os.path.exists('results/delay_pieces.csv'):
    d = pd.read_csv('results/delay_pieces.csv')
    d = d[d.steps == 60000]
    fig, ax = plt.subplots(figsize=(6, 4))
    for mult, g in d.groupby('mult'):
        g = g.groupby('delay')[['ppo_closed', 'rule_closed']].mean()
        ax.plot(g.index, g.ppo_closed, 'o-', label=f'PPO, table x{mult}')
        ax.plot(g.index, g.rule_closed, 'x--', color=ax.lines[-1].get_color(), alpha=0.6)
    ax.set_xscale('log')
    ax.set_xlabel('delay (steps)')
    ax.set_ylabel('% of gap to ideal closed')
    ax.set_title('Fake table: delay and size (solid = PPO, dashed = simple rule)')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f'{out}/fig_delay_pieces.png', dpi=150)
    plt.close(fig)

# weighted mix of the 6 forecasts (horizon 96 extension)
rows = []
for d in d96:
    p = f'results/avg_{d}.csv'
    if os.path.exists(p):
        a = pd.read_csv(p)
        rows.append({'dataset': d, 'best_single_MSE': a.best_single_mse.mean(),
                     'plain_average_MSE_gain': 100 * (1 - a.average_mse.mean() / a.best_single_mse.mean()),
                     'weighted_mix_MSE_gain': 100 * (1 - a.weighted_mse.mean() / a.best_single_mse.mean()),
                     'weighted_mix_MAE_gain': 100 * (1 - a.weighted_mae.mean() / a.best_single_mae.mean())})
if rows:
    t = pd.DataFrame(rows).set_index('dataset')
    t.loc['mean'] = t.mean()
    t.round(3).to_csv(f'{out}/table_mix_h96.csv')
    with open(f'{out}/table_mix_h96.md', 'w') as f:
        f.write(t.round(1).to_markdown())
print('written to', out, sorted(os.listdir(out)))

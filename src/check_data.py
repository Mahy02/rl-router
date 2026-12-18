# Step A1 check: rows, columns, frequency, missing values and window counts.
# Run from the repo root: python src/check_data.py
import os
import numpy as np
import pandas as pd
from data import get_borders, num_windows

seq_len, pred_len = 96, 96
names = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'weather', 'exchange_rate', 'electricity32', 'traffic32']
datasets = {n: f'data/{n}.csv' for n in names}

for name, path in datasets.items():
    if not os.path.exists(path):
        print('\n==', name, 'missing:', path)
        continue
    df = pd.read_csv(path)
    values = df.iloc[:, 1:].values
    dates = pd.to_datetime(df.iloc[:, 0])
    print('\n==', name)
    print('rows in file', len(df), '| channels', values.shape[1], '| step', dates.iloc[1] - dates.iloc[0])
    print('from', dates.iloc[0], 'to', dates.iloc[-1])
    print('missing values', int(np.isnan(values).sum()))
    if name in ('exchange_rate', 'electricity32', 'traffic32'):
        print('(dates are placeholders for this file)')
    else:
        print('dates in order and no gaps:', bool((dates.diff().dropna() == dates.iloc[1] - dates.iloc[0]).all()))

    start, end = get_borders(name, len(df), seq_len)
    print('split rows (train/val/test):', [end[0] - start[0], end[1] - end[0], end[2] - end[1]])
    counts = [num_windows(start, end, i, seq_len, pred_len) for i in range(3)]
    print('windows (train/val/test):', counts, '| after dropping first', pred_len, 'in val/test:', [counts[0], counts[1] - pred_len, counts[2] - pred_len])

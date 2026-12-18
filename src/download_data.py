# Download ETTh1 and Weather into data/.
# If a host is blocked on your network, download the file in the browser and put it in data/ by hand.
import os
import urllib.request

base = 'https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/'
ett = 'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/'
files = {
    'ETTh1.csv': ett + 'ETTh1.csv',
    'ETTh2.csv': ett + 'ETTh2.csv',
    'ETTm1.csv': ett + 'ETTm1.csv',
    'ETTm2.csv': ett + 'ETTm2.csv',
    'weather.csv': base + 'weather/weather.csv',
}

# exchange rate, electricity and traffic come as .txt.gz without dates (laiguokun benchmark files).
# We write them as csv with a placeholder date column, because load_data drops the first column.
# Electricity and traffic have 321 and 862 channels: too slow for our channel-independent LSTM,
# so we keep the first 32 channels (files electricity32.csv and traffic32.csv).
laiguokun = 'https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/'
txt_files = {
    'exchange_rate.csv': ('exchange_rate/exchange_rate.txt.gz', None, '1D'),
    'electricity32.csv': ('electricity/electricity.txt.gz', 32, '1h'),
    'traffic32.csv': ('traffic/traffic.txt.gz', 32, '1h'),
}

os.makedirs('data', exist_ok=True)
for name, url in files.items():
    path = os.path.join('data', name)
    if os.path.exists(path):
        print(name, 'already there')
        continue
    print('downloading', name)
    try:
        urllib.request.urlretrieve(url, path)
        print('  size', round(os.path.getsize(path) / 1e6, 2), 'MB')
    except Exception as e:
        print('  failed:', e, '-> download it by hand from', url)

import gzip
import numpy as np
import pandas as pd

for name, (path, keep, freq) in txt_files.items():
    out = os.path.join('data', name)
    if os.path.exists(out):
        print(name, 'already there')
        continue
    print('downloading', name)
    try:
        tmp = os.path.join('data', 'tmp.txt.gz')
        urllib.request.urlretrieve(laiguokun + path, tmp)
        values = np.loadtxt(gzip.open(tmp), delimiter=',')
        os.remove(tmp)
        if keep:
            values = values[:, :keep]
        df = pd.DataFrame(values, columns=[f'c{i}' for i in range(values.shape[1])])
        df.insert(0, 'date', pd.date_range('2000-01-01', periods=len(df), freq=freq))   # placeholder dates
        df.to_csv(out, index=False)
        print('  rows', len(df), 'channels', values.shape[1])
    except Exception as e:
        print('  failed:', e, '-> download it by hand from', laiguokun + path)

# Data loading, splits, scaling and windows.
# Guide: Phase A (steps A1-A3). Same split convention as Informer / Time-Series-Library.
import numpy as np
import pandas as pd


def load_data(path):
    # first column is the date, the rest are the channels
    df = pd.read_csv(path)
    return df.iloc[:, 1:].values.astype(np.float32)


def get_borders(name, n, seq_len):
    # returns start and end rows of [train, val, test]
    # val and test start seq_len rows early so the first window has a full lookback
    # (only the inputs borrow rows, the targets never leave their split)
    if name.startswith('ETT'):
        # the files are longer than 20 months, the papers only use the first 20
        month = 30 * 24
        if name.startswith('ETTm'):
            month = month * 4          # 15 min data
        end = [12 * month, 16 * month, 20 * month]
    else:
        # Weather and the other big files: 70 / 10 / 20
        n_train = int(n * 0.7)
        n_test = int(n * 0.2)
        n_val = n - n_train - n_test
        end = [n_train, n_train + n_val, n]
    start = [0, end[0] - seq_len, end[1] - seq_len]
    return start, end


def scale(data, start, end):
    # z-score, mean and std from the TRAIN part only
    train = data[start[0]:end[0]]
    mean = train.mean(0)
    std = train.std(0) + 1e-8
    return (data - mean) / std, mean, std


def num_windows(start, end, split, seq_len, pred_len):
    return (end[split] - start[split]) - seq_len - pred_len + 1


def make_windows(data, start, end, split, seq_len, pred_len):
    # one window = one forecast origin
    # x: [N, seq_len, C] last seq_len values, y: [N, pred_len, C] next pred_len values
    seg = data[start[split]:end[split]]
    n = num_windows(start, end, split, seq_len, pred_len)
    i = np.arange(n)
    x = seg[i[:, None] + np.arange(seq_len)]
    y = seg[i[:, None] + seq_len + np.arange(pred_len)]
    return x, y


def drop_first_h(x, y, pred_len):
    # val/test only: the router looks at errors from pred_len steps ago,
    # so the first pred_len windows are dropped for EVERY method
    return x[pred_len:], y[pred_len:]


# TODO (step A4): add_drift(data, kind, seed) -> drifted copy + label per time step
#   kinds: level jump, trend, variance burst, phase shift

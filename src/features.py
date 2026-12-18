# The router's state at window t. Guide: step D1.
#   - 6 drift numbers from the 96 steps the experts see at window t (nothing from the future)
#   - the 6 experts' errors from window t - H (from the score table, already known at time t)
#   - the average error level of those 6 numbers
# The one-hot of the previous choice is added later, inside router_env.py.
import numpy as np


def drift_stats(series, ref_len):
    # series: [rows, C] scaled data of one split (val or test, with the borrowed rows at the start)
    # window t looks at rows t .. t + ref_len - 1. Returns [n_windows, 6], averaged over channels.
    # (loop over windows, it is only a few thousand of them)
    n = len(series) - ref_len + 1
    out = np.zeros((n, 6), dtype=np.float32)
    x = np.arange(ref_len) - (ref_len - 1) / 2          # for the trend slope
    for t in range(n):
        w = series[t:t + ref_len]                       # [96, C]
        recent = w[-24:]
        out[t, 0] = w.mean()                            # level
        out[t, 1] = w.std(0).mean()                     # spread
        out[t, 2] = recent.mean() - w.mean()            # level shift: last 24 vs all 96
        out[t, 3] = recent.std(0).mean() / (w.std(0).mean() + 1e-6)   # variance ratio
        out[t, 4] = (x[:, None] * (w - w.mean(0))).sum(0).mean() / (x ** 2).sum()   # trend slope
        out[t, 5] = np.abs(np.diff(recent, axis=0)).mean()              # how jumpy it is
    return out


def make_features(series, table, ref_len, H):
    # table: [n_windows, 6] errors of the 6 experts (score table of the same split)
    # row t of the result is what the router sees when it must choose for window t.
    # The first H rows have no error history (window t - H does not exist), they are dropped by everybody.
    n = len(table)
    stats = drift_stats(series, ref_len)[:n]            # the last windows have no full target, the table stops there
    past = np.zeros_like(table)
    past[H:] = table[:n - H]                            # errors of window t - H
    level = past.mean(1, keepdims=True)
    rel = past / (level + 1e-8)                         # which expert was better, without the scale
    feats = np.concatenate([stats, rel, level], axis=1).astype(np.float32)   # 6 + 6 + 1 = 13 numbers
    return feats

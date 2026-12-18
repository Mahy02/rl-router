# The router's state at window t. Guide: step D1.
#   - 6 drift numbers from the 96 steps the experts see at window t (nothing from the future)
#   - the 6 experts' errors from window t - H (from the score table, already known at time t)
#   - the same errors averaged over the last 24 and the last 96 windows before that
#   - how far the level moved compared with the 96 steps before the window
#   - the average error level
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


def rolling_mean(past, k):
    # average of the last k rows up to and including each row (fewer rows at the start)
    cs = np.cumsum(np.vstack([np.zeros((1, past.shape[1])), past]), axis=0)
    idx = np.arange(1, len(past) + 1)
    lo = np.maximum(idx - k, 0)
    return (cs[idx] - cs[lo]) / (idx - lo)[:, None]


def make_features(series, table, ref_len, H, basic=False):
    # table: [n_windows, 6] errors of the 6 experts (score table of the same split)
    # row t of the result is what the router sees when it must choose for window t.
    # The first H rows have no error history (window t - H does not exist), they are dropped by everybody.
    n = len(table)
    stats = drift_stats(series, ref_len)[:n]            # the last windows have no full target, the table stops there

    # level compared with the ref_len steps before the window (only rows that already exist)
    shift = np.zeros((n, 1), dtype=np.float32)
    for t in range(ref_len, n):
        shift[t, 0] = series[t:t + ref_len].mean() - series[t - ref_len:t].mean()

    past = np.zeros_like(table)
    past[H:] = table[:n - H]                            # errors of window t - H
    level = past.mean(1, keepdims=True)
    rel_last = past / (level + 1e-8)                    # which expert was better 96 steps ago
    avg24 = rolling_mean(past, 24)                      # ... on average over the last 24 windows
    avg96 = rolling_mean(past, 96)                      # ... and the last 96 windows
    rel24 = avg24 / (avg24.mean(1, keepdims=True) + 1e-8)
    rel96 = avg96 / (avg96.mean(1, keepdims=True) + 1e-8)
    if basic:                                           # the first version: 6 + 6 + 1 = 13 numbers
        return np.concatenate([stats, rel_last, level], axis=1).astype(np.float32)
    feats = np.concatenate([stats, shift, rel_last, rel24, rel96, level], axis=1).astype(np.float32)
    return feats                                        # 6 + 1 + 6 + 6 + 6 + 1 = 26 numbers


def season_stats(series, ref_len):
    # how strong is the repeating pattern in the 96 steps? (nothing from the future)
    #   peak share : the biggest wave's share of all the wave strength (close to 1 = one clear cycle, small = no cycle)
    #   spread     : how many of the 48 wave sizes are needed to reach 80% of the strength (few = regular, many = messy)
    n = len(series) - ref_len + 1
    out = np.zeros((n, 2), dtype=np.float32)
    for t in range(n):
        w = series[t:t + ref_len]
        power = np.abs(np.fft.rfft(w - w.mean(0), axis=0)) ** 2        # [49, C]
        power = power[1:] + 1e-8                                       # drop the level (wave size 0)
        share = power / power.sum(0)
        out[t, 0] = share.max(0).mean()
        out[t, 1] = (np.cumsum(np.sort(share, axis=0)[::-1], axis=0) < 0.8).sum(0).mean() / len(share)
    return out


def hint_groups(series, hints, ref_len, H):
    # the three new groups of hints. hints: [n, 12] from hints_table.py (6 distances to the average forecast, 6 early errors)
    n = len(hints)
    dist, early = hints[:, :6], hints[:, 6:]
    disagree = dist.mean(1, keepdims=True)
    groups = {}
    groups['disagree'] = np.concatenate([np.log(disagree + 1e-6), dist / (disagree + 1e-8)], axis=1)      # 1 + 6
    past = np.zeros_like(early)
    past[24:] = early[:n - 24]                           # first-24-step errors of window t - 24, known now
    level = past.mean(1, keepdims=True)
    groups['early'] = np.concatenate([past / (level + 1e-8), np.log(level + 1e-6)], axis=1)               # 6 + 1
    groups['season'] = season_stats(series, ref_len)[:n]                                                  # 2
    return {k: v.astype(np.float32) for k, v in groups.items()}

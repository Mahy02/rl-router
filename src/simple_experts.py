# Experts that need no training (they look only at the last L steps of the window). x: [B, L, C] -> forecast [B, H, C].
# Idea from Dynamic TMoE: experts with different inductive biases (identity, trend, seasonality).
#   last_value : repeat the last value (identity)
#   seasonal_naive : repeat the last `period` steps again and again
#   trend_line : smooth the window, fit a straight line to the last 48 smoothed points and extend it
#   season_fft : take the 3 strongest cycles of the window (after taking out its straight line) and continue them, plus the line
import math
import torch


def last_value(x, H):
    return x[:, -1:, :].repeat(1, H, 1)


def seasonal_naive(x, H, period):
    block = x[:, -period:, :]
    reps = math.ceil(H / period)
    return block.repeat(1, reps, 1)[:, :H, :]


def smooth(x, kernel=25):
    # moving average with the edges repeated (same length as x)
    B, L, C = x.shape
    pad = (kernel - 1) // 2
    p = torch.cat([x[:, :1, :].repeat(1, pad, 1), x, x[:, -1:, :].repeat(1, pad, 1)], dim=1)
    return torch.stack([p[:, i:i + L, :] for i in range(kernel)]).mean(0)


def fit_line(y):
    # least-squares line through y [B, n, C]; returns slope and intercept (value at the first point) for every series
    n = y.shape[1]
    t = torch.arange(n, dtype=y.dtype, device=y.device)[None, :, None]
    t_mean, y_mean = t.mean(), y.mean(1, keepdim=True)
    slope = ((t - t_mean) * (y - y_mean)).sum(1, keepdim=True) / ((t - t_mean) ** 2).sum()
    intercept = y_mean - slope * t_mean
    return slope, intercept


def trend_line(x, H, n_fit=48):
    s = smooth(x)[:, -n_fit:, :]
    slope, intercept = fit_line(s)
    future = torch.arange(n_fit, n_fit + H, dtype=x.dtype, device=x.device)[None, :, None]
    return intercept + slope * future


def season_fft(x, H, k=3):
    B, L, C = x.shape
    slope, intercept = fit_line(smooth(x))                              # line through the smoothed window (smoothing keeps the cycles from tilting it)
    t_hist = torch.arange(L, dtype=x.dtype, device=x.device)[None, :, None]
    line_hist = intercept + slope * t_hist
    spec = torch.fft.rfft(x - line_hist, dim=1)                         # [B, F, C]
    mag = spec.abs()
    mag[:, 0, :] = 0                                                    # the mean is part of the line, not a cycle
    top = mag.topk(k, dim=1).indices                                    # the k strongest cycles
    keep = torch.zeros_like(mag).scatter_(1, top, 1.0)
    t_future = torch.arange(L, L + H, dtype=x.dtype, device=x.device)
    freq = torch.arange(spec.shape[1], dtype=x.dtype, device=x.device)
    phase = 2 * math.pi * freq[None, :, None, None] * t_future[None, None, :, None] / L   # [1, F, H, 1]
    wave = (2.0 / L) * mag[:, :, None, :] * keep[:, :, None, :] * torch.cos(phase + torch.angle(spec)[:, :, None, :])
    line_future = intercept + slope * t_future[None, :, None]
    return wave.sum(1) + line_future                                    # [B, H, C]

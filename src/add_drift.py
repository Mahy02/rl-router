# Fake drift for the synthetic study. Guide: step F1.
# The experts are NOT retrained: they stay as trained on the clean data.
# Only the validation and test series get changed, so we know exactly when and what kind of drift happens.
# Works on the scaled series (units of train standard deviations), all channels get the same change.
import numpy as np

KINDS = ['none', 'level', 'scale', 'ramp']


def add_drift(series, seed, seg_min=100, seg_max=400, only=0):
    # cut the series into pieces of 100-400 rows, every piece gets one random kind of drift:
    #   level : the whole piece moves up or down by 1 train-std
    #   scale : the piece swings twice as strongly around its own mean (more volatile)
    #   ramp  : the piece slowly drifts away, up to 1.5 train-stds at its end
    # only = 1, 2 or 3: every piece is either that one kind or no drift (used to train specialists); 0 = all kinds as before
    rng = np.random.RandomState(seed)
    out = series.copy()
    label = np.zeros(len(series), dtype=int)
    t = 0
    while t < len(series):
        n = rng.randint(seg_min, seg_max + 1)
        kind = rng.randint(0, 4)
        if only > 0:
            kind = only if kind % 2 == 1 else 0           # about half of the pieces get the one kind, the rest stay calm
        seg = out[t:t + n]
        m = len(seg)
        sign = rng.choice([-1.0, 1.0])
        if kind == 1:
            out[t:t + m] = seg + sign * 1.0
        elif kind == 2:
            mu = seg.mean(0)
            out[t:t + m] = mu + (seg - mu) * 2.0
        elif kind == 3:
            out[t:t + m] = seg + sign * np.linspace(0, 1.5, m)[:, None]
        label[t:t + m] = kind
        t += n
    return out.astype(np.float32), label

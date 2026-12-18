# The router must never see the future. Run: python tests/test_features.py
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from features import make_features

ref_len, H = 96, 96
rng = np.random.RandomState(0)
n = 400
series = rng.randn(n + ref_len - 1, 3).astype(np.float32)
table = rng.rand(n, 6).astype(np.float32)
base = make_features(series, table, ref_len, H)

# window t has its input in rows t .. t+95 and the errors of windows 0 .. t-H.
t = 250

# 1) change the table from window t - H + 1 on: features of window t must stay the same
table2 = table.copy()
table2[t - H + 1:] += 5
f2 = make_features(series, table2, ref_len, H)
assert np.allclose(base[:t + 1], f2[:t + 1]), 'table leak'
print('ok: errors after t - H are not used')

# 2) change the series after the last row window t reads (row t + 95): features of t must stay the same
series2 = series.copy()
series2[t + ref_len:] += 5
f3 = make_features(series2, table, ref_len, H)
assert np.allclose(base[:t + 1], f3[:t + 1]), 'series leak'
print('ok: data after the window is not used')

# 3) the last window of the history must matter (the test is able to fail)
series3 = series.copy()
series3[t + ref_len - 1] += 5
f4 = make_features(series3, table, ref_len, H)
assert not np.allclose(base[t], f4[t])
print('ok: the check can detect a change')

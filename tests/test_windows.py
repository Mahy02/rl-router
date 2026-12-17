# Checks for the data code (guide Gate A). Run: python tests/test_windows.py
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from data import get_borders, scale, num_windows, make_windows, drop_first_h

L, H = 96, 96


def test_etth1_borders():
    n = 14400
    start, end = get_borders('ETTh1', n, L)
    assert end == [8640, 11520, 14400]
    assert start == [0, 8640 - L, 11520 - L]


def test_weather_borders():
    n = 52696
    start, end = get_borders('weather', n, L)
    assert end[2] == n
    assert end[0] == int(n * 0.7)


def test_targets_stay_in_their_split():
    # time index as the data, so every value tells us its position
    n = 14400
    data = np.arange(n, dtype=np.float32).reshape(-1, 1)
    start, end = get_borders('ETTh1', n, L)
    for split in range(3):
        x, y = make_windows(data, start, end, split, L, H)
        assert len(x) == num_windows(start, end, split, L, H)
        first_target = y[0, 0, 0]
        last_target = y[-1, -1, 0]
        split_begin = [0, end[0], end[1]][split]
        assert first_target >= split_begin      # targets never come from the previous split
        if split > 0:
            assert first_target == split_begin  # val/test: only the inputs borrow rows
        assert last_target == end[split] - 1    # and never go past the end of their own split


def test_scaler_uses_train_only():
    n = 14400
    data = np.random.randn(n, 3).astype(np.float32) + np.linspace(0, 50, n)[:, None]
    start, end = get_borders('ETTh1', n, L)
    scaled, mean, std = scale(data, start, end)
    assert np.allclose(mean, data[:end[0]].mean(0))
    assert np.allclose(scaled[:end[0]].mean(0), 0, atol=1e-3)


def test_drop_first_h():
    data = np.arange(14400, dtype=np.float32).reshape(-1, 1)
    start, end = get_borders('ETTh1', 14400, L)
    x, y = make_windows(data, start, end, 2, L, H)
    x2, y2 = drop_first_h(x, y, H)
    assert len(x2) == len(x) - H
    assert (y2[0] == y[H]).all()


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok', name)

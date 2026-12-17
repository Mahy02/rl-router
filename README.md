# RL router for drift-robust forecasting

Team 8, NN&DL. Six small LSTM experts (raw / RevIN x lookback 24, 48, 96) and a PPO router
that picks one expert per window. Plan and reasons: `RL_Router_Implementation_Guide.md`.

## Layout
```
src/
  data.py           splits, scaling, windows            (done, tested)   A1-A3
  utils.py          seed, run log                       (done)
  models.py         RevIN + LSTM expert                 (todo)           B1
  train_experts.py  train the 6 experts                 (todo)           B2
  score_table.py    expert errors on every window       (todo)           C1
  features.py       router state                        (todo)           D1
  router_env.py     gym env on the score table          (todo)           D2
  train_router.py   PPO                                 (todo)           D3
  baselines.py      random, rule, ideal, supervised...  (todo)           E
  evaluate.py       scoreboard, tables, plots           (todo)           F
scripts/            one .sh per dataset (like FAN / TMoE repos)
tests/              python tests/test_windows.py
results/            checkpoints, score tables, logs (not in git)
```

## Setup
```
pip install -r requirements.txt
python tests/test_windows.py
```
Datasets go in `data/` (ETTh1.csv, weather.csv).
```
python src/download_data.py     # tries to download both
python src/check_data.py        # rows, gaps, split sizes, window counts
```
If a download is blocked, get the file by hand and put it in `data/`:
- ETTh1: https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv
- Weather: https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/weather/weather.csv

Status: data checked for ETTh1 and Weather; experts written and smoke-tested on CPU.

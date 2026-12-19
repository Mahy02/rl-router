# Study with a SHORT horizon (24 instead of 96), so the feedback delay is 4 times smaller. Declared in advance, see Explanations.md.
# Experts (12): 6 LSTMs (raw/RevIN x lookback 24,48,96), 2 DLinear, and 4 no-training experts: last value, seasonal naive, trend line, FFT cycles
# (12 columns after merging: 6 LSTM, last, snaive, trend, fft, dlin_raw, dlin_revin; the "repeat" expert is left out because at horizon 24 it equals seasonal naive).
# Datasets: ETTh1, ETTh2, electricity32, traffic32 (all hourly, daily cycle = 24 rows). Needs the csv files in the Kaggle data dataset.
# Safe to start again (finished experts are skipped). About 5-6 hours on a T4 / P100. Use "Save Version" (commit) so it keeps running with the screen closed.
# To run only some: DATASETS="ETTh1" bash scripts/run_h24.sh
REPO=https://github.com/Mahy02/rl-router.git

cd /kaggle/working
[ -d rl-router ] || git clone $REPO rl-router
cd rl-router
git pull
mkdir -p data
find /kaggle/input -name '*.csv' -exec cp {} data/ \;
mkdir -p results/checkpoints
find /kaggle/input -path '*checkpoints/*H24*.pt' -exec cp -n {} results/checkpoints/ \; 2>/dev/null

H=24
for data in ${DATASETS:-ETTh1 ETTh2 electricity32 traffic32}; do
    for seed in 2021 2022 2023; do
        python -u src/train_experts.py --data $data --horizon $H --seed $seed
        python -u src/train_experts.py --data $data --horizon $H --seed $seed --norms dlin_raw,dlin_revin --lookbacks 96
    done
    python -u src/score_table.py --data $data --horizon $H
    python -u src/score_table_ext.py --data $data --horizon $H --rules last,snaive,trend,fft --period 24
    python src/merge_tables.py --data $data --horizon $H --out results_h24
done
cd /kaggle/working
zip -qr h24_tables.zip rl-router/results_h24 rl-router/results/tables rl-router/results/run_log.csv 2>/dev/null

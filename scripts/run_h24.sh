# Study with a SHORT horizon (24 instead of 96) so the feedback delay is 4 times smaller. Declared in advance, see Explanations.md.
# Window length for ALL experts at validation/test time stays 96 (--ref_len 96). Only the forecast length (horizon) is 24.
# Experts (12): 6 LSTMs (raw/RevIN x lookback 24,48,96), 2 DLinear, and 4 no-training experts: last value, seasonal naive, trend line, FFT cycles.
# Datasets: ETTh1, ETTh2, exchange_rate (daily, the strongest drift), electricity32, traffic32 (hourly ones: daily cycle = 24 rows). Needs the csv files in the Kaggle data dataset.
#
# LIVE LOG: every epoch prints train loss and val MSE (also saved to /kaggle/working/h24_log.txt). After every seed the loss curves are
# redrawn into results/figures. The progress file /kaggle/working/h24_progress.txt says which expert is running.
# RESUME: finished experts are skipped. After every seed everything (checkpoints, curves, tables, log) is zipped to /kaggle/working/h24_backup.zip,
# so even if the session stops you can download that zip from the Output tab. To resume: add the old version's output as an Input of the new notebook
# (or upload the zip as a dataset); the script copies the old checkpoints/curves/tables back and continues where it stopped.
# About 5-6 hours on a T4 / P100. Use "Save Version" (commit) so it keeps running with the screen closed.
# To run only some: DATASETS="ETTh1" bash scripts/run_h24.sh
REPO=https://github.com/Mahy02/rl-router.git

cd /kaggle/working
[ -d rl-router ] || git clone $REPO rl-router
cd rl-router
git pull
mkdir -p data results/checkpoints results/curves results/tables results/figures
find /kaggle/input -name '*.csv' -path '*data*' -exec cp -n {} data/ \; 2>/dev/null
find /kaggle/input -name '*.csv' -not -path '*/curves/*' -not -path '*/results/*' -exec cp -n {} data/ \; 2>/dev/null

# bring back what an earlier (stopped or finished) run produced
find /kaggle/input -path '*checkpoints/*.pt' -exec cp -n {} results/checkpoints/ \; 2>/dev/null
find /kaggle/input -path '*curves/*.csv' -exec cp -n {} results/curves/ \; 2>/dev/null
find /kaggle/input -path '*tables/*.npy' -exec cp -n {} results/tables/ \; 2>/dev/null
for z in $(find /kaggle/input -name 'h24_backup.zip' 2>/dev/null); do unzip -qn $z -d /kaggle/working/restore; done
if [ -d /kaggle/working/restore ]; then
    find /kaggle/working/restore -path '*checkpoints/*.pt' -exec cp -n {} results/checkpoints/ \;
    find /kaggle/working/restore -path '*curves/*.csv' -exec cp -n {} results/curves/ \;
    find /kaggle/working/restore -path '*tables/*.npy' -exec cp -n {} results/tables/ \;
fi
echo "restored: $(ls results/checkpoints | wc -l) checkpoints, $(ls results/curves | wc -l) curves, $(ls results/tables | wc -l) tables"
ls data

LOG=/kaggle/working/h24_log.txt
PROG=/kaggle/working/h24_progress.txt
H=24

backup() {
    (cd /kaggle/working && zip -qr h24_backup.zip rl-router/results rl-router/results_h24 2>/dev/null)
    echo "$(date '+%H:%M') backup saved: $(ls rl-router/results/checkpoints | wc -l) checkpoints" | tee -a $PROG
}

{
for data in ${DATASETS:-ETTh1 ETTh2 exchange_rate electricity32 traffic32}; do
    for seed in 2021 2022 2023; do
        echo "$(date '+%H:%M') $data seed $seed: LSTM experts" | tee -a $PROG
        python -u src/train_experts.py --data $data --horizon $H --seed $seed
        echo "$(date '+%H:%M') $data seed $seed: DLinear experts" | tee -a $PROG
        python -u src/train_experts.py --data $data --horizon $H --seed $seed --norms dlin_raw,dlin_revin --lookbacks 96
        python src/plot_curves.py --data $data --horizon $H --seed $seed
        python src/plot_curves.py --data $data --horizon $H --seed $seed --prefix dlin_ --lookbacks 96
        backup
    done
    PERIOD=24; [ $data = exchange_rate ] && PERIOD=5    # exchange rate is daily data: no daily cycle, the 'season' is one business week (5 rows)
    echo "$(date '+%H:%M') $data: score tables" | tee -a $PROG
    python -u src/score_table.py --data $data --horizon $H
    python -u src/score_table_ext.py --data $data --horizon $H --rules last,snaive,trend,fft --period $PERIOD
    python src/merge_tables.py --data $data --horizon $H --out results_h24
    backup
done
echo "$(date '+%H:%M') ALL DONE" | tee -a $PROG
} 2>&1 | tee -a $LOG

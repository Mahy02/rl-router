# New kinds of experts (guide step G): DLinear and a mixed-channel LSTM, raw and RevIN, lookback 96, 3 seeds.
# Plus the table of 6 extra experts (last value, repeat last 96 steps, and these 4). Same epochs/patience/saving as run_all.sh.
# Needs the csv files in the Kaggle data dataset. Safe to start again: finished experts are skipped.
REPO=https://github.com/Mahy02/rl-router.git

cd /kaggle/working
[ -d rl-router ] || git clone $REPO rl-router
cd rl-router
git pull
mkdir -p data
find /kaggle/input -name '*.csv' -exec cp {} data/ \;
ls data

for data in ETTh1 weather exchange_rate ETTh2 ETTm1 ETTm2 electricity32 traffic32; do
    for seed in 2021 2022 2023; do
        python -u src/train_experts.py --data $data --seed $seed --norms dlin_raw,dlin_revin,mix_raw,mix_revin --lookbacks 96
    done
    python -u src/score_table_ext.py --data $data
    for seed in 2021 2022 2023; do
        python src/plot_curves.py --data $data --seed $seed --prefix dlin_ --lookbacks 96
        python src/plot_curves.py --data $data --seed $seed --prefix mix_ --lookbacks 96
    done
done

# Extra datasets: same recipe as run_all.sh (experts, score tables, headroom), 3 seeds each.
# Needs ETTh2, ETTm1, ETTm2, exchange_rate, electricity32 and traffic32 (.csv) in the Kaggle data dataset.
# Cheap datasets first. Estimated total about 5 hours on a T4 / P100 (electricity32 and traffic32 are the slowest).
# Safe to start again: finished experts are skipped.
REPO=https://github.com/Mahy02/rl-router.git

cd /kaggle/working
[ -d rl-router ] || git clone $REPO rl-router
cd rl-router
git pull
mkdir -p data
find /kaggle/input -name '*.csv' -exec cp {} data/ \;
ls data

# reuse finished experts from an earlier run if its output was added as input
mkdir -p results/checkpoints
find /kaggle/input -path '*checkpoints/*.pt' -exec cp -n {} results/checkpoints/ \; 2>/dev/null

pip install -q gymnasium stable-baselines3

# to run only some of them: DATASETS="exchange_rate ETTh2" bash scripts/run_extra.sh
for data in ${DATASETS:-ETTh2 exchange_rate ETTm1 ETTm2 electricity32 traffic32}; do
    for seed in 2021 2022 2023; do
        python src/train_experts.py --data $data --seed $seed
    done
    python src/score_table.py --data $data
    python src/headroom.py --data $data
    for seed in 2021 2022 2023; do
        python src/plot_curves.py --data $data --seed $seed
    done
done

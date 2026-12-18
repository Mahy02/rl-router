# Run everything on Kaggle (Save & Run All). Safe to start again: finished steps are skipped.
# Code comes from GitHub, the two csv files from a small Kaggle dataset.
REPO=https://github.com/Mahy02/rl-router.git

# 1. get the code and put the data next to it
cd /kaggle/working
[ -d rl-router ] || git clone $REPO rl-router
cd rl-router
git pull
mkdir -p data
# the csv files can sit in different folders depending on how Kaggle mounts the dataset
find /kaggle/input -name '*.csv' -exec cp {} data/ \;
ls data

# if an earlier run's output was added as an input, reuse its finished experts
mkdir -p results/checkpoints
find /kaggle/input -path '*checkpoints/*.pt' -exec cp -n {} results/checkpoints/ \; 2>/dev/null

# 2. packages (needs Internet on)
pip install -q gymnasium stable-baselines3

# 3. experts: ETTh1 first (small), then Weather, 3 seeds each
for seed in 2021 2022 2023; do
    python src/train_experts.py --data ETTh1 --seed $seed
done
for seed in 2021 2022 2023; do
    python src/train_experts.py --data weather --seed $seed
done

# 4. score tables (every expert on every val and test window), then the headroom check
python src/score_table.py --data ETTh1
python src/score_table.py --data weather
python src/headroom.py --data ETTh1
python src/headroom.py --data weather
for data in ETTh1 weather; do
    for seed in 2021 2022 2023; do
        python src/plot_curves.py --data $data --seed $seed
    done
done

# next steps get added here as the files are written:
# python src/train_router.py ...

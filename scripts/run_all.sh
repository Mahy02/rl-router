# Run everything on Kaggle (Save & Run All). Safe to start again: finished steps are skipped.
# Code comes from GitHub, the two csv files from a small Kaggle dataset.
REPO=https://github.com/Mahy02/rl-router.git
DATA=/kaggle/input/rl-router-data

# 1. get the code and put the data next to it
cd /kaggle/working
[ -d rl-router ] || git clone $REPO rl-router
cd rl-router
git pull
mkdir -p data
cp -n $DATA/*.csv data/

# 2. packages (needs Internet on)
pip install -q gymnasium stable-baselines3

# 3. experts: ETTh1 first (small), then Weather, 3 seeds each
for seed in 2021 2022 2023; do
    python src/train_experts.py --data ETTh1 --seed $seed
done
for seed in 2021 2022 2023; do
    python src/train_experts.py --data weather --seed $seed
done

# next steps get added here as the files are written:
# python src/score_table.py ...   python src/train_router.py ...

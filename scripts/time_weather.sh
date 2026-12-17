# One epoch of the slowest expert (Weather, RevIN, lookback 96) to measure the time.
# Writes to /tmp so nothing is saved. Multiply the printed seconds by up to 30 epochs.
cd /kaggle/working
[ -d rl-router ] || git clone https://github.com/Mahy02/rl-router.git rl-router
cd rl-router
mkdir -p data
# the csv files can sit in different folders depending on how Kaggle mounts the dataset
find /kaggle/input -name '*.csv' -exec cp {} data/ \;
ls data
python src/train_experts.py --data weather --norms revin --lookbacks 96 --epochs 1 --out /tmp/timing

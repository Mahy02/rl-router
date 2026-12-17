# One epoch of the slowest expert (Weather, RevIN, lookback 96) to measure the time.
# Writes to /tmp so nothing is saved. Multiply the printed seconds by up to 30 epochs.
cd /kaggle/working
[ -d rl-router ] || git clone https://github.com/Mahy02/rl-router.git rl-router
cd rl-router
mkdir -p data
cp -n /kaggle/input/rl-router-data/*.csv data/
python src/train_experts.py --data weather --norms revin --lookbacks 96 --epochs 1 --out /tmp/timing

#!/bin/bash
# Per-channel router study (extension). usage: bash scripts/run_channel_jobs.sh DATA SEED MODE   (MODE = ppo or noppo)
# ppo: PPO router with lambda 0 for every channel; noppo: only the cheap methods (for datasets with 21-32 channels)
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
data=$1; seed=$2; mode=$3
if [ -f results_ch/${data}_s${seed}.csv ]; then echo "done already"; exit 0; fi
if [ "$mode" = "ppo" ]; then
  python src/channel_router.py --data $data --seed $seed --lams 0
else
  python src/channel_router.py --data $data --seed $seed --no_ppo
fi

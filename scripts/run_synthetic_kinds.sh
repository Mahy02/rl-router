#!/bin/bash
# Extra study (after the real test): ETTh1 with fake drift of ONE kind at a time.
# Experts are not retrained. Val gets fake drift (seed 1), test gets other fake drift (seed 2), same for every method.
# usage: bash scripts/run_synthetic_kinds.sh level 1      (name, kind number: 1 level, 2 scale, 3 ramp, 0 mix)
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
name=$1; kind=$2; out=results_syn/$name
python src/score_table.py --data ETTh1 --drift --only $kind --out $out
python src/final_router.py --data ETTh1 --drift --only $kind --out $out
python src/baselines.py --data ETTh1 --drift --only $kind --mode test --out $out

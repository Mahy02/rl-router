#!/bin/bash
# Extra study (after the real test): fake drift of ONE kind at a time. Experts are not retrained.
# Val gets fake drift (seed 1), test gets other fake drift (seed 2), same for every method.
# usage: bash scripts/run_synthetic_kinds.sh level 1 ETTh1      (name, kind number: 1 level, 2 scale, 3 ramp, 0 mix; dataset)
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
name=$1; kind=$2; data=${3:-ETTh1}
out=results_syn/$name
if [ "$data" != "ETTh1" ]; then out=results_syn/${data}_$name; fi
if [ -f $out/baselines.csv ]; then echo "$out already done"; exit 0; fi
rm -f $out/final.csv                                   # a stopped run may have left half a file
python src/score_table.py --data $data --drift --only $kind --out $out
python src/final_router.py --data $data --drift --only $kind --out $out
python src/baselines.py --data $data --drift --only $kind --mode test --out $out

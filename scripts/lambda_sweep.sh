# Choose lambda (the price of switching). Every router is trained on the first 70% of the validation windows
# and judged on the last 30%. Run from the project folder: bash scripts/lambda_sweep.sh
mkdir -p results
LOG=results/lambda_sweep.csv
[ -f $LOG ] || echo "data,seed,tag,lambda,router,best_fixed,random,ideal,switches" > $LOG
export OMP_NUM_THREADS=1
for data in ETTh1 weather; do
  for seed in 2021 2022 2023; do
    echo "python src/train_router.py --data $data --seed $seed --lams 0,0.01,0.05,0.1,0.5 --tag sweep --log $LOG"
  done
done | xargs -P 2 -I{} sh -c "{} > /dev/null 2>&1"

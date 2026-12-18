# Which of my changes made the router better? Turn each one off, one at a time, and compare.
# Every line of results/ablation.csv is one router (dataset, seed, setting, lambda, errors on the 30% check part).
# Run from the project folder: bash scripts/ablation.sh
mkdir -p results
LOG=results/ablation.csv
[ -f $LOG ] || echo "data,seed,tag,lambda,router,best_fixed,random,ideal,switches" > $LOG
export OMP_NUM_THREADS=1
for data in ETTh1 weather; do
  for seed in 2021 2022 2023; do
    C="python src/train_router.py --data $data --seed $seed --log $LOG"
    echo "$C --lams 0,0.05 --tag full"
    echo "$C --lams 0.05 --tag raw_reward --raw_reward"
    echo "$C --lams 0.05 --tag basic_feats --basic_feats"
    echo "$C --lams 0.05 --tag no_scale --no_scale"
    echo "$C --lams 0.05 --tag gamma_099 --gamma 0.99"
    echo "$C --lams 0.05 --tag original --raw_reward --basic_feats --no_scale --gamma 0.99"
  done
done | xargs -P 2 -I{} sh -c "{} > /dev/null 2>&1"

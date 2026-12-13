#!/usr/bin/env bash
# Experiment 6: 50K baseline retrained with training seed 2000 (only change), then 10-task eval in two balanced streams.
set -u
R=~/vla_lab_runs; RUN=$R/smolvla_50k_s2000; OUT=$R/eval_50k_s2000; L=$R/train_50k_s2000.log
say() { echo "$1 $(date '+%m-%d %H:%M:%S')"; }
fail() { say "STAGE_FAILED: $1"; exit 1; }
cd ~/lightwheel_rby1_transfer
[ -e $RUN ] && fail "$RUN already exists"
say TRAIN_START
./vla_lab/train_smolvla.sh --output_dir $RUN --steps=50000 --policy.scheduler_decay_steps=50000 --seed=2000 > $L 2>&1
CK=$RUN/checkpoints/050000/pretrained_model
grep -q "End of training" $L && [ -f $CK/model.safetensors ] || fail train
say TRAIN_DONE; sleep 30
./vla_lab/eval_smolvla.sh --policy-path $CK --output $OUT --tasks "T7 T9 T4 T6" > $R/eval_50k_s2000_a.log 2>&1 &
sleep 60
./vla_lab/eval_smolvla.sh --policy-path $CK --output $OUT --tasks "T1 T8 T10 T5 T3 T2" > $R/eval_50k_s2000_b.log 2>&1 &
wait
say EVAL_DONE
./run_python.sh vla_lab/scripts/eval_summary.py --output $OUT 2>&1 | tail -14

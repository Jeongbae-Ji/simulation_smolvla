#!/usr/bin/env bash
# Experiment 10 (H9): 50K baseline with the training length doubled again (100K steps, decay 100K; only change), then 10-task eval.
set -u
R=~/vla_lab_runs; RUN=$R/smolvla_100k; OUT=$R/eval_100k; L=$R/train_100k.log
say() { echo "$1 $(date '+%m-%d %H:%M:%S')"; }
fail() { say "STAGE_FAILED: $1"; exit 1; }
cd ~/lightwheel_rby1_transfer
[ -e $RUN ] && fail "$RUN already exists"
( while true; do echo "$(date +%H:%M:%S) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" >> $R/train_100k_vram.log; sleep 30; done ) & MON=$!
say TRAIN_START
./vla_lab/train_smolvla.sh --output_dir $RUN --steps=100000 --policy.scheduler_decay_steps=100000 --save_freq=25000 > $L 2>&1
kill $MON
CK=$RUN/checkpoints/100000/pretrained_model
grep -q "End of training" $L && [ -f $CK/model.safetensors ] || fail train
say TRAIN_DONE; sleep 30
./vla_lab/eval_smolvla.sh --policy-path $CK --output $OUT --tasks "T7 T9 T4 T6" > $R/eval_100k_a.log 2>&1 &
sleep 60
./vla_lab/eval_smolvla.sh --policy-path $CK --output $OUT --tasks "T1 T8 T10 T5 T3 T2" > $R/eval_100k_b.log 2>&1 &
wait
say EVAL_DONE
./run_python.sh vla_lab/scripts/eval_summary.py --output $OUT 2>&1 | tail -14

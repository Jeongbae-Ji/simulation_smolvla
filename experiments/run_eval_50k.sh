#!/usr/bin/env bash
# Wait for the 50K training to finish, then evaluate on T1 T7 T8 (seeds 100000-100049) in two parallel streams.
set -u
R=~/vla_lab_runs; L=$R/train_50k.log; E=~/lightwheel_rby1_transfer/vla_lab/eval_smolvla.sh
CK=$R/smolvla_50k/checkpoints/050000/pretrained_model; OUT=$R/eval_50k
while pgrep -f "vla_lab/scripts/train_smolvla.py" >/dev/null; do sleep 60; done
if ! grep -q "End of training" $L || [ ! -f $CK/model.safetensors ]; then echo "TRAIN_FAILED $(date)"; tail -5 $L; exit 1; fi
echo "TRAIN_DONE $(date)"; sleep 30
cd ~/lightwheel_rby1_transfer
$E --policy-path $CK --output $OUT --tasks "T7" > $R/eval_50k_a.log 2>&1 &
sleep 60
$E --policy-path $CK --output $OUT --tasks "T1 T8" > $R/eval_50k_b.log 2>&1 &
wait
echo "EVAL_DONE $(date)"
~/lightwheel_rby1_transfer/run_python.sh ~/lightwheel_rby1_transfer/vla_lab/scripts/eval_summary.py --output $OUT 2>&1 | tail -6

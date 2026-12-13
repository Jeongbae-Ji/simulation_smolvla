#!/usr/bin/env bash
# H7: swap T4 <-> T8 instructions (same objects, different instruction), eval only, 50K and vision models, seeds 100000-100049.
set -u
R=~/vla_lab_runs; E=~/lightwheel_rby1_transfer/vla_lab/eval_smolvla.sh
I4="Open the top drawer of the cabinet."
I8="Stack the black bowl in the middle on the black bowl at the back."
cd ~/lightwheel_rby1_transfer
run() {  # $1 checkpoint  $2 output
    $E --policy-path $1 --output $2 --tasks T4 --instruction "$I8" && \
    $E --policy-path $1 --output $2 --tasks T8 --instruction "$I4"
}
echo "START $(date)"
run $R/smolvla_50k/checkpoints/050000/pretrained_model $R/eval_h7_50k > $R/eval_h7_50k.log 2>&1 &
sleep 60
run $R/smolvla_vision/checkpoints/050000/pretrained_model $R/eval_h7_vision > $R/eval_h7_vision.log 2>&1 &
wait
echo "EVAL_DONE $(date)"

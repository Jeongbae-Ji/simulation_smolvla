#!/usr/bin/env bash
# Experiment 9 (H8): experiment 7 (trainable vision encoder) with the vision encoder lr 1e-5 (expB/train_vision_lr.py), then 10-task eval.
set -u
R=~/vla_lab_runs; RUN=$R/smolvla_vision_lr; OUT=$R/eval_vision_lr; L=$R/train_vision_lr.log
say() { echo "$1 $(date '+%m-%d %H:%M:%S')"; }
fail() { say "STAGE_FAILED: $1"; exit 1; }
cd ~/lightwheel_rby1_transfer
[ -e $RUN ] && fail "$RUN already exists"
( while true; do echo "$(date +%H:%M:%S) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" >> $R/vision_lr_vram.log; sleep 30; done ) & MON=$!
say TRAIN_START
HF_HUB_OFFLINE=1 ./run_python.sh $R/expB/train_vision_lr.py --max-vram-gb 7.0 -- \
    --policy.path=lerobot/smolvla_base --policy.device=cuda --policy.push_to_hub=false \
    --policy.scheduler_decay_steps=50000 --dataset.repo_id=local/RBY1-T1-T10-Oracle \
    --dataset.root=$HOME/datasets/vla_lab/merged/RBY1-T1-T10-Oracle \
    --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.left": "observation.images.camera2", "observation.images.right": "observation.images.camera3"}' \
    --batch_size=16 --steps=50000 --save_freq=5000 --log_freq=100 --num_workers=4 --seed=1000 --wandb.enable=false \
    --output_dir $RUN > $L 2>&1
kill $MON
CK=$RUN/checkpoints/050000/pretrained_model
grep -q "End of training" $L && [ -f $CK/model.safetensors ] || fail train
grep PEAK $L
say TRAIN_DONE; sleep 30
./vla_lab/eval_smolvla.sh --policy-path $CK --output $OUT --tasks "T7 T9 T4 T6" > $R/eval_vision_lr_a.log 2>&1 &
sleep 60
./vla_lab/eval_smolvla.sh --policy-path $CK --output $OUT --tasks "T1 T8 T10 T5 T3 T2" > $R/eval_vision_lr_b.log 2>&1 &
wait
say EVAL_DONE
./run_python.sh vla_lab/scripts/eval_summary.py --output $OUT 2>&1 | tail -14

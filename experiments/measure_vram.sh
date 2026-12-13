#!/usr/bin/env bash
# nvidia-smi peak VRAM for the final model's training config (300 steps; peak is reached in the first steps) and evaluation (T4, 3 episodes).
set -u
D=~/vla_lab_runs/vram_check; cd ~/lightwheel_rby1_transfer
sample() { while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) | $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | tr '\n' ';')"; sleep 1; done; }
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > $D/before.txt
sample > $D/train_smi.log & S=$!
./vla_lab/train_smolvla.sh --output_dir $D/train_probe --steps=300 --policy.scheduler_decay_steps=50000 --save_freq=100000 > $D/train_probe.log 2>&1
kill $S; echo TRAIN_PROBE_DONE $(grep -c "End of training" $D/train_probe.log)
sleep 10
sample > $D/eval_smi.log & S=$!
./vla_lab/eval_smolvla.sh --policy-path ~/vla_lab_runs/smolvla_50k/checkpoints/050000/pretrained_model --output $D/eval_probe --tasks T4 --episodes 3 > $D/eval_probe.log 2>&1
kill $S; echo EVAL_PROBE_DONE; tail -3 $D/eval_probe.log
for f in train_smi eval_smi; do echo "$f peak total MiB: $(awk '{print $2}' $D/$f.log | sort -n | tail -1)"; done

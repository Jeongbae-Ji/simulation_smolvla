#!/usr/bin/env bash
# Experiment 5 (A): oracle demos per task 50 -> 100 (50 new layouts, seeds 1000+, no noise),
# train 50K exactly like smolvla_50k, then evaluate T1 T7 T8 first and the other 7 tasks after.
# Stops (no retry) at the first failed stage and prints STAGE_FAILED.
set -u
R=~/vla_lab_runs; P=~/lightwheel_rby1_transfer; D=~/datasets/vla_lab_more; LG=$R/expA_logs
MERGED=$D/merged/RBY1-T1-T10-Oracle100; RUN=$R/smolvla_data100; OUT=$R/eval_data100
mkdir -p $LG $D
say() { echo "$1 $(date '+%m-%d %H:%M:%S')"; }
fail() { say "STAGE_FAILED $1"; exit 1; }

# 0. wait for the running 50K evaluation to finish (GPU is shared)
while pgrep -f "vla_lab/eval_smolvla.sh" >/dev/null; do sleep 60; done
say EVAL50K_FINISHED; sleep 30

# 1. collect (4 workers) and export+validate each task as soon as its collection ends
cd $P
worker() {
    for T in "$@"; do
        ./vla_lab/collect_oracle.sh --task $T --num-demos 50 --seed-start 1000 --output $D/$T/oracle > $LG/collect_$T.log 2>&1
        s=$D/$T/oracle_raw/oracle_summary.json
        if [ ! -f $s ] || ! grep -q '"saved": 50' $s; then echo "COLLECT_FAILED $T" >> $LG/status; continue; fi
        echo "COLLECTED $T $(date +%H:%M)" >> $LG/status
        ( ./export_dataset.sh --output $D/$T/oracle --format rby1 --validate > $LG/export_$T.log 2>&1
          echo "EXPORTED $T rc=$? $(date +%H:%M)" >> $LG/status ) &
    done
    wait
}
say COLLECT_START
worker T9 & sleep 20
worker T5 T6 & sleep 20
worker T10 T7 T4 & sleep 20
worker T3 T8 T1 T2 &
wait
say COLLECT_EXPORT_DONE
cat $LG/status
for T in T1 T2 T3 T4 T5 T6 T7 T8 T9 T10; do
    v=$D/$T/validation.json
    [ -f $v ] || fail "no validation.json for $T"
    ~/miniforge3/envs/lerobot-arena/bin/python -c "
import json,sys; v=json.load(open('$v'))
ok=v.get('episodes')==50 and v.get('numeric_arrays_exact_to_raw') is True and v.get('all_video_frame_counts_match') is True
print('$T', v.get('episodes'), v.get('frames'), 'OK' if ok else 'BAD'); sys.exit(0 if ok else 1)" || fail "validation $T"
done

# 2. merge: original 500 + new 500
rm -rf $MERGED
./run_python.sh vla_lab/scripts/merge_datasets.py \
    --inputs ~/datasets/vla_lab/T{1,2,3,4,5,6,7,8,9,10}/oracle $D/T{1,2,3,4,5,6,7,8,9,10}/oracle \
    --output $MERGED > $LG/merge.log 2>&1 || fail merge
grep MERGED $LG/merge.log
grep -q "MERGED .*: 1000 episodes, .* 10 tasks" $LG/merge.log || fail "merge count"

# 3. train: identical to smolvla_50k except the dataset
say TRAIN_START
VLA_DATASET_ROOT=$MERGED ./vla_lab/train_smolvla.sh --output_dir $RUN \
    --steps=50000 --policy.scheduler_decay_steps=50000 > $R/train_data100.log 2>&1
CK=$RUN/checkpoints/050000/pretrained_model
grep -q "End of training" $R/train_data100.log && [ -f $CK/model.safetensors ] || fail train
say TRAIN_DONE; sleep 30

# 4. evaluate: T7 | T1 T8 first, then the remaining tasks
./vla_lab/eval_smolvla.sh --policy-path $CK --output $OUT --tasks "T7 T9 T6" > $R/eval_data100_a.log 2>&1 &
sleep 60
./vla_lab/eval_smolvla.sh --policy-path $CK --output $OUT --tasks "T1 T8 T10 T5 T3 T2 T4" > $R/eval_data100_b.log 2>&1 &
wait
say EVAL_DONE
./run_python.sh vla_lab/scripts/eval_summary.py --output $OUT 2>&1 | tail -14

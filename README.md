# RB-Y1 SmolVLA 성공률 향상 연구 (1조)

오라클 시범으로 미세조정한 SmolVLA가 RB-Y1 T1~T10에서 왜 성공률이 낮은지 진단하고, 원인을 하나씩 바꿔 검증한 기록입니다.
코드는 `lightwheel_rby1_transfer` 저장소를 기준으로 한 **변경분**만 담았습니다.

## 최종 모델

| 항목 | 값 |
|---|---|
| 모델 | `lerobot/smolvla_base`에서 시작, 학습 범위·구조는 실습 기본값 그대로 (행동 전문가만 학습) |
| 바꾼 것 | 학습량: 25,000 → **50,000 step**, 학습률 스케줄 길이도 50,000으로 맞춤 |
| 데이터 | 실습 매뉴얼의 오라클 시범 그대로, task당 50개 (총 **500개**, 188,466 프레임), 수집 seed 0~55 |
| 학습 | batch 16, 학습 seed 1000, 마지막 체크포인트(050000) 사용, 학습 시간 3시간 49분 |
| 최대 VRAM (nvidia-smi, GPU 전체) | 학습 7,431MiB · 평가 5,662MiB (데스크톱 프로세스 264MiB 포함, 학습 프로세스만 6,590MiB · 평가 4,887MiB), RTX 5080 16GB |
| 공개 seed 100000~100049 성공률 | **73.2 ± 24.6%** (task 10개 성공률의 평균 ± 표준편차, 기준선 57.0 ± 31.7%) |
| 가중치 | Hugging Face Hub: https://huggingface.co/jibaejeong/rby1-smolvla-50k (`pretrained_model` 폴더만) |

task별 성공 수 (50회 중): T1 48, T2 35, T3 22, T4 44, T5 50, T6 49, T7 15, T8 42, T9 36, T10 25.

## 재현 순서

모든 명령은 `~/lightwheel_rby1_transfer`에서, 실습 매뉴얼의 환경(`lerobot-arena`)으로 실행합니다.

### 1. 데이터 (실습 매뉴얼과 동일)

```bash
cd ~/lightwheel_rby1_transfer
for T in T1 T2 T3 T4 T5 T6 T7 T8 T9 T10; do
    ./vla_lab/collect_oracle.sh --task $T --num-demos 50 --seed-start 0
    ./export_dataset.sh --output ~/datasets/vla_lab/$T/oracle --format rby1 --validate
done
./run_python.sh vla_lab/scripts/merge_datasets.py \
    --inputs ~/datasets/vla_lab/T{1,2,3,4,5,6,7,8,9,10}/oracle \
    --output ~/datasets/vla_lab/merged/RBY1-T1-T10-Oracle
```

### 2. 학습 (최종 모델)

```bash
./vla_lab/train_smolvla.sh --output_dir ~/vla_lab_runs/smolvla_50k \
    --steps=50000 --policy.scheduler_decay_steps=50000
# 결과: ~/vla_lab_runs/smolvla_50k/checkpoints/050000/pretrained_model  (last -> 050000)
```

### 3. 평가

```bash
./vla_lab/eval_smolvla.sh \
    --policy-path ~/vla_lab_runs/smolvla_50k/checkpoints/050000/pretrained_model \
    --output ~/vla_lab_runs/eval_50k
```

추론 설정은 바꾸지 않았습니다(`--n-action-steps` 기본값). 업로드한 가중치로 평가하는 명령은 `EVAL_COMMAND.txt`에 있습니다.

## 실험 요약

한 번에 한 요인만 바꾸고, 평가는 task당 50회(seed 100000~100049)로 같은 seed끼리 짝지어 비교했습니다. 비교하는 조건은 모두 마지막 체크포인트를 썼습니다(H3만 중간 체크포인트 비교).

| 실험 | 바꾼 한 가지 | 시범 수 | 학습량 · 시간 | 결과 (평균 ± 표준편차) | 판정 |
|---|---|---|---|---|---|
| 기준선 | 실습 매뉴얼 그대로 | 500 | 25K · 1시간 56분 | 57.0 ± 31.7% | 조교 57.2% 재현 |
| H1 재계획 | 평가 때 `--n-action-steps 10` | 500 | 기준선 모델 | T4 68 → 28%, T7 14 → 0% | 기각 |
| H2 DART 교정 시범 | 수집 때 접근 구간 실행 행동에 노이즈 σ 0.03 | 500 | 25K · 1시간 56분 | 42.4 ± 28.0% | 기각 |
| H3 체크포인트 | 15K · 20K 체크포인트 평가 (T1·T7·T8) | 500 | 기준선 학습 | 40.0 / 44.0 / 48.7% | 기각 (학습 부족 신호) |
| **H4 학습량** | **50K step** | 500 | 50K · 3시간 49분 | **73.2 ± 24.6%** | **채택 (최종 모델)** |
| H5 시범 수 | task당 50 → 100개 (새 배치, 수집 seed 1000~) | 1,000 | 50K · 3시간 49분 | 70.6 ± 21.7% | 채택 안 함 |
| seed 반복 (보조) | 학습 seed 2000 | 500 | 50K · 3시간 48분 | 71.6 ± 23.4% | 학습 잡음 측정용, 제출 모델 아님 |
| H6 비전 학습 | 비전 인코더(86M)만 학습 | 500 | 50K · 10시간 8분 | 69.4 ± 39.2% | 기각 |
| H7 지시문 맞바꿔 평가 | T4 ↔ T8 지시문 교체(학습 없음) | – | 평가만 | 두 모델 모두 원래 동작 50 → 0회 | 지시문 문제 아님 |
| H8 비전 학습률 | 비전 인코더 학습률만 1e-5 | 500 | 50K · 10시간 6분 | 55.6 ± 27.4% | 기각 |
| H9 학습량 100K | 100K step | 500 | 100K · 7시간 37분 | 78.8 ± 21.3% | 채택 후보 (seed 1개, 확인 전이라 제출 모델은 50K) |

학습 seed 반복은 "학습을 다시 돌리면 결과가 얼마나 흔들리는가"를 재기 위한 보조 실험입니다. 제출 모델과 모든 비교 조건은 학습 seed 1000입니다. 이 실험으로 task당 9회 이하의 차이는 seed 하나로 판단하지 않는다는 기준을 세웠습니다.

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `vla_lab/scripts/collect_oracle.py` | H2용 수정본. `--action-noise`, `--noise-corr`, `--noise-only-approach` 옵션 추가(기본값 0이면 원본과 동작이 같음). 원본 대비 변경은 `experiments/collect_oracle_dart.patch` |
| `experiments/train_vision.py` | H6 래퍼: `train_smolvla.py`를 그대로 실행하되 비전 인코더만 학습 가능하게 하고, 메모리를 맞추려 gradient checkpointing 적용 |
| `experiments/run_*.sh` | 각 실험의 학습 → 평가 파이프라인 (`run_eval_50k.sh` 최종 모델 평가, `run_expA.sh` H5, `run_seed2000.sh` seed 반복, `run_vision.sh` H6) |
| `experiments/run_h7.sh`, `eval_smolvla_instruction.patch` | H7: T4 ↔ T8 지시문을 맞바꿔 평가(학습 없음). 패치는 `eval_smolvla.py`에 진단용 `--instruction` 옵션을 추가(안 주면 원본과 동작이 같음). 동작 분류는 `analysis/h7_behavior.py`, 결과는 `results/eval_h7/behavior.md` |
| `experiments/train_vision_lr.py`, `run_vision_lr.sh` | H8: H6과 같고 비전 인코더 학습률만 1e-5. 결과는 `results/eval_vision_lr/` |
| `experiments/run_100k.sh` | H9: 50K 모델과 같고 학습 step만 100K. 결과는 `results/eval_100k/` |
| `experiments/measure_vram.sh` | 최종 모델 설정의 학습·평가 최대 VRAM을 nvidia-smi로 측정 |
| `analysis/` | 실패 분석 스크립트 (잡는 위치 `grasp_offset_ckpt.py`, 서랍 당기기 `pull3.py`, 10개 task 짝 비교 `paired10.py`, 그리퍼 닫는 위치 `first_close.py`, 문 각도 `t5_door.py` 등) |
| `results/` | 조건별 평가 결과(`results.json`)와 실패 단계 분류(`failure_analysis.*`) |
| `docs/` | 발표자료(`VLA_SmolVLA_발표자료.pptx`, 성공·실패 영상 포함), 실험 논리 요약(`VLA_실험논리_요약.txt`), 전체 실험 일지(`EXPERIMENT_LOG.md`) |

H2 데이터 수집 예시:

```bash
./vla_lab/collect_oracle.sh --task T7 --num-demos 50 --seed-start 0 \
    --action-noise 0.03 --noise-corr 0.9 --noise-only-approach --output ~/datasets/vla_lab_dart/T7/oracle
```

## 제약 조건 확인

- 평가 환경(장면, asset, 카메라 3대, 15fps, success_original, eval_horizons.json)은 바꾸지 않았습니다.
- 학습 시범은 seed 0~9999에서만 수집했습니다(기준선 0~55, H5 추가분 1000~). 평가 seed로 수집한 시범은 없습니다.
- 시범 수는 최대 1,000개(H5), 최종 모델은 500개입니다.
- 모든 학습은 `--max-vram-gb 7.0` 제한으로 실행했고, 16GB를 넘은 적이 없습니다.

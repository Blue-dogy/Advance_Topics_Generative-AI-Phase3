#!/usr/bin/env bash
# (선택) 학생을 처음부터 다시 학습: 외부 초록에 교사(4B SC 5표본) → 투표 → 학습 데이터 → LoRA 학습.
# 체크포인트에 이미 학습 데이터(training/distill_ext)와 어댑터(weights/student_lora)가 있으므로 재현에는 필요 없다.
# 필요: :1235 에 원래 4B 서버 (교사 단계). 학습 단계 전에 그 서버를 끈다 (GPU 메모리).
# 사용: STAGE=teacher bash scripts/train_student.sh   → 서버 끄고 →   STAGE=train bash scripts/train_student.sh
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=${BASE:-/home/work/paperlingo/models/Qwen3-4B-Instruct-2507}
STAGE=${STAGE:-teacher}
if [ "$STAGE" = teacher ]; then
  for s in 1 2 3 4 5; do
    python task1/run_agent.py --papers data/external_papers.jsonl --name ext_sc_$s --mode llm --prompt cot \
        --temperature 0.7 --seed $s --workers 4 | grep "1792/1792" || true
  done
  python task1/vote.py runs/ext_sc_1 runs/ext_sc_2 runs/ext_sc_3 runs/ext_sc_4 runs/ext_sc_5 --out ext_sc5
  python task1/distill_data.py --teacher runs/ext_sc5 --papers data/external_papers.jsonl --out data/distill_ext
else
  python task1/distill_train.py --model "$BASE" --data data/distill_ext --out runs/distill_ext --epochs 2 --merge
fi

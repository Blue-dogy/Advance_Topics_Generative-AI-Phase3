#!/usr/bin/env bash
# 버전 A (제출 #16, 52.4점): 원래 Qwen3-4B-Instruct-2507 Q8_0, 두 단계 CoT, 온도 0.7, seed 1~10, Borda 투표.
# 필요: :1235 에 원래 4B 모델 서버 (RUN.md 2단계).  사용: bash scripts/run_sc10.sh   (이름 바꾸기: NAME=xxx)
set -uo pipefail
cd "$(dirname "$0")/.."
NAME=${NAME:-sc10}
FILL=inputs/fill_base_v2.jsonl
URL=${URL:-http://127.0.0.1:1235}
curl -sf "$URL/health" >/dev/null || { echo "서버가 응답하지 않습니다: $URL (RUN.md 2단계)"; exit 1; }
mkdir -p logs
SECONDS=0
runs=""
for s in 1 2 3 4 5 6 7 8 9 10; do
  python task1/run_agent.py --split eval --name "${NAME}_$s" --mode llm --prompt cot --temperature 0.7 \
      --seed "$s" --workers 4 --fill-from "$FILL" > "logs/${NAME}_$s.log" 2>&1
  echo "seed $s: $(grep -E '1044/1044' "logs/${NAME}_$s.log" | tail -1)  (누적 $((SECONDS / 60))분)"
  runs="$runs runs/${NAME}_$s"
done
python task1/vote.py $runs --out "$NAME"
python task1/run_agent.py --split eval --name "$NAME" --mode llm --fill-from "$FILL" | tail -4
python task1/validate.py "runs/$NAME/submission.jsonl" --split eval | tail -8
echo "완료 $((SECONDS / 60))분 · 제출 파일: runs/$NAME/submission.jsonl"

#!/usr/bin/env bash
# 버전 B (제출 #17, 52.3점): 증류 학생 (Qwen3-4B + LoRA 병합, Q8_0), base 프롬프트, 온도 0, 논문당 호출 1번.
# 필요: :1235 에 학생 모델 서버 (RUN.md 3단계).  사용: bash scripts/run_student.sh   (이름 바꾸기: NAME=xxx)
set -uo pipefail
cd "$(dirname "$0")/.."
NAME=${NAME:-student}
FILL=inputs/fill_base_v2.jsonl
URL=${URL:-http://127.0.0.1:1235}
curl -sf "$URL/health" >/dev/null || { echo "서버가 응답하지 않습니다: $URL (RUN.md 3단계)"; exit 1; }
mkdir -p logs
SECONDS=0
python task1/run_agent.py --split eval --name "$NAME" --mode llm --prompt base --workers 4 \
    --fill-from "$FILL" > "logs/$NAME.log" 2>&1
grep -E '1044/1044' "logs/$NAME.log" | tail -1
tail -3 "logs/$NAME.log"
python task1/validate.py "runs/$NAME/submission.jsonl" --split eval | tail -8
echo "완료 $((SECONDS / 60))분 · 제출 파일: runs/$NAME/submission.jsonl"

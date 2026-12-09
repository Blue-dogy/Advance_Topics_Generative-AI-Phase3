#!/usr/bin/env bash
# 클러스터의 phase3 폴더에서 실행: 코드 + 입력 + 학생 LoRA 가중치 + 참고 결과를 한 폴더로 모으고 zip으로 묶는다.
# 모델 파일(GGUF 4GB대, HF 8GB)은 넣지 않는다 — 공개 모델이라 RUN.md의 명령으로 받는다. 학생은 LoRA 어댑터만 넣는다.
# 사용: cd /home/work/paperlingo/phase3 && bash scripts/make_checkpoint.sh
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-/home/work/paperlingo/checkpoint}
NAME=${NAME:-paperlingo_task1_checkpoint}
D="$OUT/$NAME"

need() { [ -e "$1" ] || { echo "없음: $1  (클러스터 phase3 폴더에서 실행했는지 확인)"; exit 1; }; }
for f in runs/base_v2/submission_fixed.jsonl runs/distill_ext/adapter runs/agent_sc10/picks.jsonl \
         runs/agent_sc10/submission.jsonl runs/agent_student/picks.jsonl runs/agent_student/submission.jsonl \
         runs/ext_sc5/picks.jsonl data/distill_ext/train.jsonl; do need "$f"; done

# 복사는 cp 대신 읽기/쓰기로 한다: 이 스토리지(NFS)에서 cp는 서버 쪽 복사(copy_file_range)를 쓰다가
# handle_async_copy 에서 영원히 멈췄다 (2026-12-04, 2.5MB 파일). cat/tar는 그 기능을 쓰지 않는다.
put() {  # put 원본... 대상(폴더 또는 파일 이름)
  local dst="${!#}" f
  for f in "${@:1:$#-1}"; do
    if [ -d "$dst" ]; then cat "$f" > "$dst/$(basename "$f")"; else cat "$f" > "$dst"; fi
  done
}
putdir() { mkdir -p "$2"; tar -C "$1" -cf - . | tar -C "$2" -xf -; }  # putdir 원본폴더 새폴더

rm -rf "$D"
mkdir -p "$D"/{task1,scripts,inputs,weights,reference,training,docs,data}
put task1/*.py task1/README.md "$D/task1"
put scripts/*.sh "$D/scripts"
put RUN.md DESIGN.md submissions.csv paperlingo-evaluation-papers.jsonl "$D"
put docs/EXPERIMENTS.md docs/PROGRESS_REPORT.md "$D/docs"
put data/example_papers.jsonl data/example_gold.jsonl data/external_papers.jsonl "$D/data"

# 입력: 후보가 10개보다 적은 논문의 빈자리 채우기용 이전 실행 결과 (#2 v2 기준선 + 후처리)
put runs/base_v2/submission_fixed.jsonl "$D/inputs/fill_base_v2.jsonl"
# 학생 가중치: LoRA 어댑터만 (학습 중간 checkpoint-* 폴더는 넣지 않는다)
putdir runs/distill_ext/adapter "$D/weights/student_lora"
if [ -f runs/distill_ext/train_config.json ]; then put runs/distill_ext/train_config.json "$D/weights/student_lora"; fi
# 학습 재현 자료: 교사 투표 결과, 학습/검증 데이터, 학습 로그
put runs/ext_sc5/picks.jsonl "$D/training/teacher_ext_sc5_picks.jsonl"
putdir data/distill_ext "$D/training/distill_ext"
if [ -f runs/distill_ext_train.log ]; then put runs/distill_ext_train.log "$D/training"; fi
# 참고: 실제로 제출한 실행의 고른 번호와 제출 파일 (재현 시험에서 비교)
put runs/agent_sc10/picks.jsonl "$D/reference/sc10_picks.jsonl"
put runs/agent_sc10/submission.jsonl "$D/reference/sc10_submission.jsonl"
put runs/agent_student/picks.jsonl "$D/reference/student_picks.jsonl"
put runs/agent_student/submission.jsonl "$D/reference/student_submission.jsonl"
echo "복사 완료 → 환경 기록·해시·압축 (모델 파일 해시에 1~3분)"
find "$D" -name "__pycache__" -prune -exec rm -rf {} +

# 실행 환경 기록
{
  echo "작성: $(date '+%Y-%m-%d %H:%M')"
  python --version 2>&1
  python -c "import torch, transformers, peft; print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__)" 2>&1 | tail -1 || true
  echo "llama.cpp commit: $(git -C /home/work/cfagent/llama.cpp rev-parse --short HEAD 2>/dev/null || echo '확인 못 함')"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || true
  echo "버전 A 모델 파일 sha256 (unsloth/Qwen3-4B-Instruct-2507-GGUF, Q8_0):"
  sha256sum /home/work/paperlingo/models/Qwen3-4B-Instruct-2507-Q8_0.gguf 2>/dev/null || echo "  (모델 파일을 찾지 못함)"
} > "$D/ENVIRONMENT.txt"

(cd "$D" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)

cd "$OUT"
rm -f "$NAME.zip"
python -m zipfile -c "$NAME.zip" "$NAME"
echo "--- $D"
cat "$D/ENVIRONMENT.txt"
du -sh "$D" "$OUT/$NAME.zip"

#!/usr/bin/env bash
# 학생 모델 GGUF 만들기: 공개 Qwen3-4B-Instruct-2507(HF) + weights/student_lora → 병합(BF16) → Q8_0 GGUF.
# 필요: torch, transformers==4.57.1, peft==0.17.1, llama.cpp 소스 (convert_hf_to_gguf.py).
# 사용: BASE=<HF 모델 폴더> LLAMA=<llama.cpp 폴더> OUT=<출력 폴더> bash scripts/build_student_model.sh
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=${BASE:-/home/work/paperlingo/models/Qwen3-4B-Instruct-2507}
LLAMA=${LLAMA:-/home/work/cfagent/llama.cpp}
OUT=${OUT:-/home/work/paperlingo/models/student_repro}
mkdir -p "$OUT"
python task1/merge_lora.py --base "$BASE" --adapter weights/student_lora --out "$OUT/merged"
python "$LLAMA/convert_hf_to_gguf.py" "$OUT/merged" --outtype q8_0 \
    --outfile "$OUT/Qwen3-4B-PaperLingo-student-Q8_0.gguf"
ls -lh "$OUT/Qwen3-4B-PaperLingo-student-Q8_0.gguf"

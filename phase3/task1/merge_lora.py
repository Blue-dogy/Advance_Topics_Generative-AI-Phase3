"""학생 모델 다시 만들기: 공개 Qwen3-4B-Instruct-2507(HF 형식) + 체크포인트의 LoRA 어댑터 → 합친 모델(BF16, HF 형식).

합친 모델은 원래 모델과 크기가 같다 (4.0B). 그 뒤 llama.cpp의 convert_hf_to_gguf.py로 Q8_0 GGUF를 만든다
(scripts/build_student_model.sh 가 두 단계를 한 번에 한다).

    python task1/merge_lora.py --base /path/Qwen3-4B-Instruct-2507 --adapter weights/student_lora --out /path/merged
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="HF 형식 Qwen/Qwen3-4B-Instruct-2507 폴더")
    ap.add_argument("--adapter", default="weights/student_lora")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(model, args.adapter)
    merged = model.merge_and_unload()
    n = sum(p.numel() for p in merged.parameters())
    merged.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.adapter).save_pretrained(args.out)
    print(f"합친 모델 {n / 1e9:.2f}B 파라미터 → {args.out}")


if __name__ == "__main__":
    main()

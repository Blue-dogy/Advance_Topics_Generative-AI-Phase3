"""증류 ② 학생 학습: Qwen3-4B-Instruct-2507에 LoRA를 붙여 교사의 선택을 따라 하도록 SFT.

손실은 assistant 답(JSON) 토큰에만 건다 (프롬프트 토큰은 -100으로 가림).
학습이 끝나면 LoRA 어댑터를 저장하고, --merge 이면 원래 가중치에 합쳐 runs/<out>/merged 에 BF16으로 저장한다.
그 뒤 llama.cpp로 GGUF Q8_0으로 바꿔 llama-server로 띄운다 (docs/EXPERIMENTS.md 의 명령 참고).

필요: torch, transformers, peft (클러스터 GPU 세션). A5000 24GB에서 BF16 + gradient checkpointing으로
약 12~16GB를 쓴다 → 학습하는 동안 p3server(:1235)는 끈다.

사용:
    python task1/distill_train.py --model /home/work/paperlingo/models/Qwen3-4B-Instruct-2507 \
        --data data/distill --out runs/distill_lora --epochs 2 --merge
"""
import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


def encode(tok, messages, max_len):
    """input_ids와 labels (프롬프트 부분은 -100)."""
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(messages, tokenize=False)
    if not full.startswith(prompt):  # 템플릿이 답 앞에 다른 토큰을 넣는 경우 대비
        full = prompt + messages[-1]["content"] + "<|im_end|>\n"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if len(f_ids) > max_len:
        return None
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return {"input_ids": f_ids, "labels": labels}


def load(path, tok, max_len):
    rows, dropped = [], 0
    for line in open(path, encoding="utf-8"):
        ex = encode(tok, json.loads(line)["messages"], max_len)
        if ex is None:
            dropped += 1
        else:
            rows.append(ex)
    print(f"{path}: {len(rows)}개 (길어서 뺀 것 {dropped}개)")
    return rows


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id)
    labels = torch.full((len(batch), n), -100)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L] = torch.tensor(b["input_ids"])
        labels[i, :L] = torch.tensor(b["labels"])
        mask[i, :L] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF 형식 Qwen3-4B-Instruct-2507 폴더")
    ap.add_argument("--data", default="data/distill")
    ap.add_argument("--out", default="runs/distill_lora")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--merge", action="store_true", help="학습 후 LoRA를 합친 전체 모델도 저장")
    args = ap.parse_args()

    out = Path(args.out)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map={"": 0})
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.r, lora_alpha=args.alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    train = load(Path(args.data) / "train.jsonl", tok, args.max_len)
    val = load(Path(args.data) / "val.jsonl", tok, args.max_len)
    targs = TrainingArguments(
        output_dir=str(out), num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.accum, lr_scheduler_type="cosine", warmup_ratio=0.05,
        logging_steps=10, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        bf16=True, seed=args.seed, report_to=[], remove_unused_columns=False)
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=val,
                      data_collator=lambda b: collate(b, tok.pad_token_id))
    trainer.train()
    print("val loss:", trainer.evaluate())
    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    (out / "train_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    if args.merge:
        merged = model.merge_and_unload()
        merged.save_pretrained(out / "merged", safe_serialization=True)
        tok.save_pretrained(out / "merged")
        print(f"합친 모델: {out / 'merged'}  → convert_hf_to_gguf.py 로 Q8_0 변환")


if __name__ == "__main__":
    main()

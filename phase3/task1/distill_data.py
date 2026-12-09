"""증류 ① 학습 데이터 만들기: 교사 모델이 고른 번호(picks.jsonl)를 학생(4B)용 대화 데이터로 바꾼다.

교사 = 클러스터에서 띄운 더 큰 오픈 모델 (예: Gemma 4 12B, :1234). 교사 실행은 run_agent.py 그대로:
    python task1/run_agent.py --split eval --mode llm --name teacher_cot --prompt cot \
        --base-url http://127.0.0.1:1234/v1 --model gemma --workers 2

입력은 논문 초록과 후보 목록뿐이고 정답 라벨은 쓰지 않는다 (교사의 선택만 흉내 낸다).
학생이 실제로 받을 프롬프트(--prompt, 기본 base)로 user 메시지를 만들고,
assistant 답은 {"picks": [...]}. --with-reasoning 이면 교사의 생각(1단계)을 대화에 넣고 답만 배우게 한다 (프롬프트 cot).

출력: data/distill/train.jsonl, val.jsonl, val_ids.txt  (논문 ID 해시로 90/10 고정 분할)

사용:
    python task1/distill_data.py --teacher runs/ext_sc5 --papers data/external_papers.jsonl --out data/distill_ext

주의: 평가셋 초록으로 학습하면 학생은 시험 논문의 교사 답을 외운다(일반화가 아니라 암기,
큰 교사라면 사실상 큰 모델의 결과를 내는 셈). 그래서 학습은 평가셋과 겹치지 않는 외부 초록으로 한다.
"""
import argparse
import hashlib
import json

from candidates import ranked
from common import EVAL_PAPERS, ROOT, read_jsonl
from run_agent import COT_ANSWER, K, pick_messages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="교사 run 폴더 (picks.jsonl)")
    ap.add_argument("--prompt", default="base", help="학생이 추론 때 쓸 프롬프트")
    ap.add_argument("--with-reasoning", action="store_true", help="교사의 reasoning까지 따라 하게 (prompt=cot)")
    ap.add_argument("--papers", default=str(EVAL_PAPERS),
                    help="교사가 고른 초록 파일. 평가셋으로 학습하면 답을 외우므로 외부 초록(data/external_papers.jsonl)을 쓴다")
    ap.add_argument("--max-cands", type=int, default=40, help="run_agent.py와 같아야 한다")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--out", default="data/distill")
    args = ap.parse_args()
    if args.with_reasoning:
        args.prompt = "cot"

    teacher = {r["paper_id"]: r for r in read_jsonl(ROOT / args.teacher / "picks.jsonl") if r.get("error") is None}
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    n = {"train": 0, "val": 0}
    skipped = 0
    files = {k: open(out / f"{k}.jsonl", "w", encoding="utf-8") for k in n}
    val_ids = []
    eval_ids = {p["paper_id"] for p in read_jsonl(EVAL_PAPERS)}
    papers = read_jsonl(args.papers)
    leak = sum(p["paper_id"] in eval_ids for p in papers)
    if leak:
        print(f"⚠ 평가셋 논문 {leak}편이 학습 입력에 들어 있다 (학생이 답을 외울 수 있음)")
    for p in papers:
        t = teacher.get(p["paper_id"])
        cands = ranked(p["abstract"])[: args.max_cands]
        picks = [i for i in (t or {}).get("picks", []) if isinstance(i, int) and 1 <= i <= len(cands)][:K]
        if not t or not picks:
            skipped += 1
            continue
        msgs = pick_messages(p, cands, args.prompt)
        if args.with_reasoning:  # run_agent의 cot와 같은 두 단계 대화 (손실은 마지막 답에만)
            msgs += [{"role": "assistant", "content": t.get("reasoning", "")},
                     {"role": "user", "content": COT_ANSWER}]
        msgs += [{"role": "assistant", "content": json.dumps({"picks": picks})}]
        h = int(hashlib.md5(p["paper_id"].encode()).hexdigest(), 16) % 1000
        split = "val" if h < args.val_frac * 1000 else "train"
        files[split].write(json.dumps({"paper_id": p["paper_id"], "messages": msgs}, ensure_ascii=False) + "\n")
        n[split] += 1
        if split == "val":
            val_ids.append(p["paper_id"])
    for f in files.values():
        f.close()
    (out / "val_ids.txt").write_text("\n".join(val_ids) + "\n", encoding="utf-8")
    (out / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"train {n['train']}편 · val {n['val']}편 · 건너뜀 {skipped}편 → {out}")


if __name__ == "__main__":
    main()

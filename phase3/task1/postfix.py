"""제출 파일 후처리 (코드만, LLM 다시 안 부름): 원문에 맞춰 고치고 깨진 문항을 정리한다.

사용:
    python task1/postfix.py runs/base_full/submission.jsonl --split eval
    → runs/base_full/submission_fixed.jsonl  (원본은 그대로 둠)

하는 일 (문항마다):
1. 표현이 원문에 그대로 있으면 둔다.
2. 대소문자만 다르면 원문 표기로 되돌린다 (예: 'benefiting from' → 'Benefiting from').
3. 그래도 원문에 없으면 문항을 뺀다 (원문에 없는 표현은 점수가 나지 않음).
4. 정답 보기가 표현 안에 대소문자만 다르게 있으면 표현 속 표기로 맞춘다.
5. 보기가 정규화 후 겹치면, 겹친 오답을 다른 단어로 바꾼다.
6. 같은 논문 안에서 같은 표현이 또 나오면 뒤의 것을 뺀다 (중복은 0점).
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

from common import EVAL_PAPERS, EXAMPLE_PAPERS, locate, read_jsonl, write_jsonl
from validate import norm

FALLBACK = ["of", "to", "for", "with", "in", "on", "by", "from", "at", "as", "into", "about",
            "that", "which", "what", "where", "is", "are", "was", "be", "the", "a", "an", "this"]


def locate_ci(text, phrase):
    """대소문자를 무시하고 단어 경계가 맞는 첫 출현의 원문 표기. 없으면 None."""
    phrase = phrase.strip()
    if not phrase:
        return None
    m = re.search(r"(?<![A-Za-z0-9])" + re.escape(phrase) + r"(?![A-Za-z0-9])", text, flags=re.IGNORECASE)
    return m.group(0) if m else None


def fix_question(abstract, q, stats):
    expr = str(q.get("expression_text", "")).strip()
    if locate(abstract, expr) is None:
        original = locate_ci(abstract, expr)
        if original is None:
            stats["dropped_not_in_abstract"] += 1
            return None
        stats["case_restored"] += 1
        expr = original

    options = [str(o) for o in q.get("options", [])]
    aid = q.get("answer_id")
    if len(options) != 4 or not isinstance(aid, int) or not 0 <= aid <= 3:
        stats["kept_broken_structure"] += 1
        return {"expression_text": expr, "options": options, "answer_id": aid}

    # 정답 보기를 표현 속 표기에 맞춘다
    if locate(expr, options[aid]) is None:
        original = locate_ci(expr, options[aid])
        if original is not None:
            options[aid] = original
            stats["answer_case_restored"] += 1

    # 겹치는 오답 바꾸기 (정답은 그대로)
    seen = {norm(options[aid])}
    for i in range(4):
        if i == aid:
            continue
        if not options[i].strip() or norm(options[i]) in seen:
            options[i] = next(w for w in FALLBACK if norm(w) not in seen and norm(w) not in map(norm, options))
            stats["distractor_replaced"] += 1
        seen.add(norm(options[i]))
    return {"expression_text": expr, "options": options, "answer_id": aid}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--split", choices=["example", "eval"], default="eval")
    ap.add_argument("--out", help="기본: 같은 폴더의 submission_fixed.jsonl")
    args = ap.parse_args()

    papers = {p["paper_id"]: p for p in read_jsonl(EXAMPLE_PAPERS if args.split == "example" else EVAL_PAPERS)}
    rows = read_jsonl(args.submission)
    stats = Counter()
    out_rows = []
    for r in rows:
        p = papers.get(r.get("paper_id"))
        if p is None:
            out_rows.append(r)
            continue
        fixed, seen = [], set()
        for q in r.get("questions", []):
            stats["questions_in"] += 1
            fq = fix_question(p["abstract"], q, stats)
            if fq is None:
                continue
            key = norm(fq["expression_text"])
            if key in seen:
                stats["dropped_duplicate"] += 1
                continue
            seen.add(key)
            fixed.append(fq)
        stats["questions_out"] += len(fixed)
        out_rows.append({"paper_id": r["paper_id"], "questions": fixed[:10]})

    out = Path(args.out) if args.out else Path(args.submission).with_name("submission_fixed.jsonl")
    write_jsonl(out, out_rows)
    print(f"입력 문항 {stats['questions_in']} → 출력 {stats['questions_out']}")
    for k, label in [("case_restored", "대소문자 원문 표기로 복구"), ("dropped_not_in_abstract", "원문에 없어 뺌"),
                     ("answer_case_restored", "정답 보기 표기 맞춤"), ("distractor_replaced", "겹친 오답 교체"),
                     ("dropped_duplicate", "중복 표현 뺌"), ("kept_broken_structure", "구조 깨짐 (그대로 둠)")]:
        print(f"  {label:18} {stats[k]}")
    print(f"저장: {out}")
    print(f"검사: python task1/validate.py {out} --split {args.split} --show 10")


if __name__ == "__main__":
    sys.exit(main())

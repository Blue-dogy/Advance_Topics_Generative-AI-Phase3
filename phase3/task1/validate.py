"""제출 파일 검사: 사이트에 올리기 전에 구조 오류와 4가지 코드 검사(Qcheck)를 로컬에서 확인한다.

사용:
    python task1/validate.py runs/base_50/submission.jsonl --split eval
    python task1/validate.py runs/base_50/submission.jsonl --split eval --show 20   # 실패 문항 20개 보기

코드 검사 (사이트 02 / CODE CHECKS):
    format      비어 있지 않은 문자열 4개 (1~1000자)
    no_dup      대소문자·공백·유니코드 정규화 후 서로 다른 보기
    designated  answer_id가 0~3 정수이고, 그 보기가 표현 안에 있어 빈칸을 만들 수 있음
    unique      빈칸과 일치하는 보기가 정확히 1개
그 밖에: 표현이 초록에 그대로 있는지(located), 논문당 10개 이하, 같은 논문 안 중복 표현.
Qcheck는 '참조 표현과 일치한 문항' 중 통과 비율이라 정답을 모르는 평가셋에서는 정확히 못 구한다.
여기서는 모든 문항의 통과율을 보여 준다.
"""
import argparse
import re
import sys
import unicodedata
from collections import Counter

from common import EVAL_PAPERS, EXAMPLE_PAPERS, locate, read_jsonl

MAX_QUESTIONS = 10


def norm(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip().casefold()


def check_question(abstract, q):
    """{검사 이름: 통과 여부}와 실패 이유 목록."""
    reasons = []
    expr = q.get("expression_text")
    options = q.get("options")
    aid = q.get("answer_id")

    structure = isinstance(expr, str) and expr.strip() != "" and isinstance(options, list)
    located = structure and locate(abstract, expr) is not None
    if not structure:
        reasons.append("구조 오류 (expression_text / options)")
    elif not located:
        reasons.append("표현이 초록에 그대로 없음")

    fmt = (isinstance(options, list) and len(options) == 4
           and all(isinstance(o, str) and 1 <= len(o.strip()) and len(o) <= 1000 for o in options))
    if not fmt:
        reasons.append("보기 형식: 비어 있지 않은 문자열 4개가 아님")

    no_dup = fmt and len({norm(o) for o in options}) == 4
    if fmt and not no_dup:
        reasons.append("보기 중복")

    designated = (fmt and isinstance(aid, int) and not isinstance(aid, bool) and 0 <= aid <= 3
                  and structure and locate(expr, options[aid]) is not None)
    if not designated:
        reasons.append("지정 정답: answer_id가 잘못됐거나 그 보기가 표현 안에 없음")

    unique = False
    if designated:
        blank = options[aid]
        unique = sum(norm(o) == norm(blank) for o in options) == 1
        if not unique:
            reasons.append("빈칸과 일치하는 보기가 1개가 아님")

    checks = {"located": located, "format": fmt, "no_dup": no_dup, "designated": designated, "unique": unique}
    return checks, reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--split", choices=["example", "eval"], default="eval")
    ap.add_argument("--show", type=int, default=10, help="실패 문항 몇 개를 보여 줄지")
    args = ap.parse_args()

    papers = {p["paper_id"]: p for p in read_jsonl(EXAMPLE_PAPERS if args.split == "example" else EVAL_PAPERS)}
    rows = read_jsonl(args.submission)

    problems, totals, fails = [], Counter(), []
    seen_ids = Counter(r.get("paper_id") for r in rows)
    for pid, n in seen_ids.items():
        if n > 1:
            problems.append(f"paper_id {pid}가 {n}번 나옴")
    unknown = [r.get("paper_id") for r in rows if r.get("paper_id") not in papers]
    if unknown:
        problems.append(f"이 split에 없는 paper_id {len(unknown)}개 (예: {unknown[:3]})")

    n_questions = 0
    per_paper = []
    for r in rows:
        p = papers.get(r.get("paper_id"))
        qs = r.get("questions")
        if p is None or not isinstance(qs, list):
            continue
        per_paper.append(len(qs))
        if len(qs) > MAX_QUESTIONS:
            problems.append(f"{p['paper_id']}: 문항 {len(qs)}개 (최대 {MAX_QUESTIONS})")
        dup = [e for e, c in Counter(norm(q.get("expression_text", "")) for q in qs).items() if c > 1]
        totals["dup_expression"] += len(dup)
        for q in qs:
            n_questions += 1
            checks, reasons = check_question(p["abstract"], q)
            for k, v in checks.items():
                totals[k] += v
            totals["all_pass"] += all(checks.values())
            if reasons:
                fails.append((p["paper_id"], q.get("expression_text"), q.get("options"), q.get("answer_id"), reasons))

    print(f"논문 {len(rows)}편 (split 전체 {len(papers)}편) · 문항 {n_questions}개 · "
          f"논문당 평균 {n_questions / max(1, len(per_paper)):.2f}개 · 빈 논문 {per_paper.count(0)}편")
    missing = len(set(papers) - set(seen_ids))
    if missing:
        print(f"  제출 안 된 논문 {missing}편 → 사이트에서는 그 논문의 참조 표현도 Recall 분모에 들어감 (--pad-all)")
    if n_questions:
        print("\n검사                 통과율")
        for k, label in [("located", "표현이 초록에 있음"), ("format", "보기 형식"), ("no_dup", "보기 중복 없음"),
                         ("designated", "지정 정답"), ("unique", "유일한 정답"), ("all_pass", "모두 통과")]:
            print(f"  {label:14} {totals[k] / n_questions:6.1%}  ({totals[k]}/{n_questions})")
        print(f"  같은 논문 안 중복 표현 {totals['dup_expression']}개 (중복은 0점)")

    if problems:
        print("\n파일 문제:")
        for s in problems[:20]:
            print("  -", s)
    if fails and args.show:
        print(f"\n실패 문항 (앞 {min(args.show, len(fails))}개 / 전체 {len(fails)}개):")
        for pid, expr, opts, aid, reasons in fails[:args.show]:
            print(f"  [{pid}] {expr!r} options={opts} answer_id={aid}")
            print(f"      → {'; '.join(reasons)}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

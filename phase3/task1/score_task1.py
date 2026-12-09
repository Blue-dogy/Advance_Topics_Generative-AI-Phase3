"""Task 1 로컬 채점: 예시 논문 2편의 공개 정답으로 Recall / Precision / F1을 계산한다.

사용:
    python task1/score_task1.py submission.jsonl            # 예시 논문만 채점
    python task1/score_task1.py submission.jsonl --detail   # 표현별 점수 표시

평가 논문 1,044편의 정답은 비공개라 여기서는 채점할 수 없다 (사이트에 제출).
"""
import argparse
import sys

from common import EXAMPLE_GOLD, EXAMPLE_PAPERS, locate, match, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--detail", action="store_true")
    args = ap.parse_args()

    papers = {p["paper_id"]: p for p in read_jsonl(EXAMPLE_PAPERS)}
    gold = {g["paper_id"]: [e["text"] for e in g["expressions"]] for g in read_jsonl(EXAMPLE_GOLD)}
    subs = {row["paper_id"]: row for row in read_jsonl(args.submission)}

    total_c = total_n = total_g = 0.0
    for pid, refs in gold.items():
        abstract = papers[pid]["abstract"]
        exprs = [q.get("expression_text", "") for q in subs.get(pid, {}).get("questions", [])]
        pairs = match(abstract, exprs, refs)
        c = sum(x[2] for x in pairs)
        total_c, total_n, total_g = total_c + c, total_n + len(exprs), total_g + len(refs)
        print(f"[{pid}] 제출 {len(exprs)} / 참조 {len(refs)} / 일치 점수 합 {c:.2f}")
        if args.detail:
            for s, r, cr in pairs:
                where = "" if locate(abstract, s) else "  ← 원문에 없음"
                print(f"   {cr:4.2f}  {s!r} → {r!r}{where}")
            hit = {r for _, r, _ in pairs if r}
            for r in refs:
                if r not in hit:
                    print(f"   miss  {r!r}")

    recall = total_c / total_g if total_g else 0
    precision = total_c / total_n if total_n else 0
    f1 = 2 * total_c / (total_n + total_g) if total_n + total_g else 0
    print(f"\nRecall {recall:.3f}  Precision {precision:.3f}  F1 {f1:.3f}")
    print(f"(최종 점수의 Task 1 몫 = 50 × Recall = {50 * recall:.1f})")


if __name__ == "__main__":
    sys.exit(main())

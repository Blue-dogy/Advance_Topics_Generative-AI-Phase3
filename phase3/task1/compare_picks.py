"""두 실행의 고른 번호가 얼마나 같은지 (라벨 없이 보는 지표).

증류: 학생이 검증용 논문(val_ids.txt)에서 교사를 얼마나 따라 하는지 → 학습 전(원래 4B)과 후를 비교.
self-consistency: 표본끼리 얼마나 다른지 (vote.py도 같은 값을 출력).

    python task1/compare_picks.py runs/teacher_cot runs/student_base --ids data/distill/val_ids.txt
"""
import argparse

from vote import jaccard, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--ids", help="이 논문들만 (한 줄에 하나)")
    args = ap.parse_args()
    a, b = load(args.a), load(args.b)
    ids = set(a) & set(b)
    if args.ids:
        ids &= {line.strip() for line in open(args.ids, encoding="utf-8") if line.strip()}
    ids = sorted(ids)
    if not ids:
        print("겹치는 논문 없음")
        return
    jac = sum(jaccard(a[i], b[i]) for i in ids) / len(ids)
    top1 = sum(bool(a[i]) and bool(b[i]) and a[i][0] == b[i][0] for i in ids) / len(ids)
    top5 = sum(len(set(a[i][:5]) & set(b[i][:5])) / 5 for i in ids) / len(ids)
    print(f"{len(ids)}편  Jaccard {jac:.3f} · 1순위 일치 {top1:.3f} · 상위 5개 겹침 {top5:.3f}")


if __name__ == "__main__":
    main()

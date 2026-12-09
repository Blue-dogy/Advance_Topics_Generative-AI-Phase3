"""Self-consistency: 같은 후보 목록에서 여러 번 고른 결과(picks.jsonl 여러 개)를 투표로 합친다.

표본은 run_agent.py를 --temperature 0.7 --seed 1..N (또는 프롬프트를 바꿔) 여러 번 돌려 만든다.
후보 목록이 같아야 번호가 같은 후보를 가리킨다 (--max-cands, candidates.py를 바꾸지 말 것).

방법:
  borda    순위 점수: 1등 10점, 2등 9점 … 10등 1점을 더한다 (기본)
  count    몇 번 뽑혔는지만 센다 (다수결)

결과 runs/<out>/picks.jsonl 을 만든 뒤 run_agent.py --mode llm --name <out> 을 돌리면
"이번에 실행 0편"으로 투표 결과만 써서 제출 파일을 만든다.

사용:
    python task1/vote.py runs/sc_1 runs/sc_2 runs/sc_3 runs/sc_4 runs/sc_5 --out sc_vote5
"""
import argparse
import itertools
import json
from collections import defaultdict

from common import ROOT, read_jsonl

K = 10


def load(run_dir):
    path = ROOT / run_dir / "picks.jsonl" if not str(run_dir).endswith(".jsonl") else ROOT / run_dir
    rows = {}
    for r in read_jsonl(path):
        if r.get("error") is None:
            seen, clean = set(), []
            for i in r["picks"]:
                if isinstance(i, int) and i not in seen:
                    seen.add(i)
                    clean.append(i)
            rows[r["paper_id"]] = clean[:K]
    return rows


def vote(samples, method="borda"):
    """samples: [[번호, ...], ...] → 투표 순서대로 번호 최대 K개."""
    score, first = defaultdict(float), {}
    for s in samples:
        for rank, i in enumerate(s):
            score[i] += 1 if method == "count" else K - rank
            first[i] = min(first.get(i, rank), rank)
    order = sorted(score, key=lambda i: (-score[i], first[i], i))
    return order[:K]


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="runs/<name> 폴더 (picks.jsonl이 있는 곳)")
    ap.add_argument("--out", required=True, help="결과 run 이름 → runs/<out>/picks.jsonl")
    ap.add_argument("--method", choices=["borda", "count"], default="borda")
    args = ap.parse_args()

    runs = [load(r) for r in args.runs]
    ids = sorted(set().union(*runs))
    out_dir = ROOT / "runs" / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    pair_j, n_missing = [], 0
    with open(out_dir / "picks.jsonl", "w", encoding="utf-8") as f:
        for pid in ids:
            samples = [r[pid] for r in runs if pid in r]
            n_missing += len(samples) < len(runs)
            pair_j += [jaccard(a, b) for a, b in itertools.combinations(samples, 2)]
            f.write(json.dumps({"paper_id": pid, "picks": vote(samples, args.method), "error": None,
                                "votes": len(samples)}) + "\n")
    (out_dir / "vote_config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    print(f"{len(ids)}편 투표 완료 ({len(runs)}개 표본, 일부 표본이 빠진 논문 {n_missing}편)")
    if pair_j:
        print(f"표본끼리 평균 Jaccard {sum(pair_j) / len(pair_j):.3f}  (1이면 매번 똑같이 고름 → 투표 효과 없음)")
    print(f"다음: python task1/run_agent.py --split eval --mode llm --name {args.out} --fill-from ...")


if __name__ == "__main__":
    main()

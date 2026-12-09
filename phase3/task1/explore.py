"""탐색 단계: 규칙 후보에 없는 표현(초록의 1~4단어 구간)을 기억 점수로 골라 시험해 본다.

규칙 후보만으로는 정답의 약 27%가 후보 목록에 없다 (feedback_exp/README.md). 기억은 단어 특징을 배웠으므로
규칙이 만들지 않은 구간에도 점수를 매길 수 있다. 그 점수가 맞는지는 제출해서 피드백을 받아야 안다.

  A 절반 (피드백을 쓰는 논문): 활용 K-n개 (기억 순서, 규칙 후보) + 탐색 n개 (라벨이 아직 없는 구간 중 기억 점수 상위).
      탐색 구간은 이미 찾은 정답(인정 점수 1)과 겹치지 않게 한다. 부분 점수만 받은 표현과는 겹쳐도 된다 (경계가 다른 정답일 수 있다).
  B 절반 (피드백을 쓰지 않는 논문): 활용만. --pool ngram 이면 규칙 후보 + 구간 후보를 합쳐 기억 순서로 고른다 (라벨은 쓰지 않는다).

    python task1/explore.py --memory weights/memory.json --explore 5 --out agent_explore1
    python task1/explore.py --memory weights/memory.json --explore 0 --pool ngram --out agent_mem_ngram   # 탐색 없이 넓은 후보에서 활용만
"""
import argparse
import json
import re

from candidates import ranked
from common import EVAL_PAPERS, ROOT, TOKEN_RE, locate, read_jsonl, write_jsonl
from memory import K, LABELS, feats, score
from questions import build_question
from validate import check_question

SENT_END = re.compile(r"[.;:?!()\[\]]")


def ngrams(abstract, max_n=4):
    """문장 안의 1~max_n단어 구간. 제출하면 사이트가 첫 출현 위치로 읽으므로 첫 출현인 것만 남긴다."""
    toks = [(m.start(), m.end()) for m in TOKEN_RE.finditer(abstract)]
    out, seen = [], set()
    for i, (s, _) in enumerate(toks):
        for j in range(i, min(i + max_n, len(toks))):
            e = toks[j][1]
            if SENT_END.search(abstract[s:e]):
                break
            text = abstract[s:e]
            if text.lower() in seen or locate(abstract, text) != (s, e):
                continue
            seen.add(text.lower())
            out.append({"text": text, "start": s, "end": e, "type": ""})
    return out


def overlaps(c, spans):
    return any(c["start"] < e and s < c["end"] for s, e in spans)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory", default="weights/memory.json")
    ap.add_argument("--explore", type=int, default=5, help="A 절반 논문마다 탐색에 쓸 자리 수")
    ap.add_argument("--pool", choices=["rules", "ngram"], default="rules", help="활용 때 쓸 후보: 규칙만 / 규칙 + 구간")
    ap.add_argument("--max-n", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    w = json.loads((ROOT / args.memory).read_text(encoding="utf-8"))["weights"]
    lab = json.loads(LABELS.read_text(encoding="utf-8"))["papers"]  # A 절반만 들어 있다
    rows, log, n = [], [], {"explore": 0, "exploit": 0, "short": 0, "ngram_exploit": 0}
    for p in read_jsonl(EVAL_PAPERS):
        abstract, pid = p["abstract"], p["paper_id"]
        rules = ranked(abstract)
        rule_spans = {(c["start"], c["end"]) for c in rules}
        grams = [g for g in ngrams(abstract, args.max_n) if (g["start"], g["end"]) not in rule_spans]
        sc = lambda c: score(w, feats(c["text"], c["start"], c["type"]))
        pool = sorted(rules + (grams if args.pool == "ngram" else []), key=lambda c: -sc(c))
        known = {(s, e): cr for s, e, cr, *_ in lab.get(pid, {}).get("items", [])}
        n_exp = args.explore if pid in lab else 0

        qs, used, texts, marks = [], [], set(), []

        def add(c, kind, limit):
            if len(qs) >= limit or c["text"].lower() in texts:
                return
            if kind == "exploit" and overlaps(c, used):
                return
            q = build_question(c["text"], c["type"], pid)
            if not all(check_question(abstract, q)[0].values()):
                return
            qs.append(q)
            used.append((c["start"], c["end"]))
            texts.add(c["text"].lower())
            marks.append([c["start"], c["end"], kind, round(sc(c), 2)])
            n[kind] += 1
            n["ngram_exploit"] += kind == "exploit" and (c["start"], c["end"]) not in rule_spans

        for c in pool:  # 활용
            add(c, "exploit", K - n_exp)
        if n_exp:  # 탐색: 라벨 없는 구간, 이미 찾은 정답이나 다른 탐색 구간과 겹치지 않게
            found = [sp for sp, cr in known.items() if cr >= 0.999]
            taken = []
            for c in sorted(grams, key=lambda c: -sc(c)):
                if len(qs) >= K:
                    break
                if (c["start"], c["end"]) in known or overlaps(c, found) or overlaps(c, taken):
                    continue
                before = len(qs)
                add(c, "explore", K)
                if len(qs) > before:
                    taken.append((c["start"], c["end"]))
        for c in pool:  # 모자라면 활용으로 채운다
            add(c, "exploit", K)
        n["short"] += len(qs) < K
        rows.append({"paper_id": pid, "questions": qs})
        log.append({"paper_id": pid, "half": "A" if pid in lab else "B", "items": marks})

    out_dir = ROOT / "runs" / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "submission.jsonl", rows)
    write_jsonl(out_dir / "explore_log.jsonl", log)
    (out_dir / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(rows)}편 · 활용 {n['exploit']}개 (그중 규칙 밖 구간 {n['ngram_exploit']}개) · 탐색 {n['explore']}개 · "
          f"10개 미만 {n['short']}편 → runs/{args.out}/submission.jsonl")


if __name__ == "__main__":
    main()

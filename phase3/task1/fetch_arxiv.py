"""증류용 외부 초록 모으기: arXiv 공식 API에서 평가셋과 같은 분야의 다른 논문 초록을 받는다.

- 평가셋(1,044편)·예시 논문의 ID는 버전을 떼고 비교해 모두 뺀다 → 학습 데이터와 시험 데이터가 겹치지 않는다.
- 분야는 평가셋의 domain.code(147개)마다 같은 수만큼 받아 분야 분포를 맞춘다.
- 시기는 분야마다 무작위 시작 위치(start)로 받아 최근 논문에만 쏠리지 않게 한다.
- arXiv API 이용 규칙대로 요청 사이에 3초 쉰다. 정답 라벨은 없다 (초록만).

출력: data/external_papers.jsonl  (평가셋과 같은 형식: paper_id, paper_name, domain, categories, abstract)

    python task1/fetch_arxiv.py --per-cat 14
"""
import argparse
import json
import random
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from common import DATA, EVAL_PAPERS, EXAMPLE_PAPERS, read_jsonl

API = "http://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom"}


def base_id(arxiv_id):
    """'http://arxiv.org/abs/0706.2392v2' → '0706.2392', 'cond-mat/0004152v1' → 'cond-mat/0004152'."""
    i = arxiv_id.split("/abs/")[-1]
    return re.sub(r"v\d+$", "", i)


def query(cat, start, n):
    params = urllib.parse.urlencode({"search_query": f"cat:{cat}", "start": start, "max_results": n,
                                     "sortBy": "submittedDate", "sortOrder": "descending"})
    req = urllib.request.Request(f"{API}?{params}", headers={"User-Agent": "paper-abstract-research-script/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        root = ET.fromstring(r.read())
    total = int(root.findtext("{http://a9.com/-/spec/opensearch/1.1/}totalResults") or 0)
    out = []
    for e in root.findall("a:entry", NS):
        pid = base_id(e.findtext("a:id", "", NS))
        abstract = " ".join(e.findtext("a:summary", "", NS).split())
        title = " ".join(e.findtext("a:title", "", NS).split())
        cats = [c.get("term") for c in e.findall("a:category", NS)]
        out.append({"paper_id": pid, "paper_name": title, "domain": {"code": cat}, "categories": cats,
                    "abstract": abstract})
    return out, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cat", type=int, default=14, help="분야마다 받을 논문 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DATA / "external_papers.jsonl"))
    args = ap.parse_args()

    evals = read_jsonl(EVAL_PAPERS)
    banned = {base_id(p["paper_id"]) for p in evals} | {base_id(p["paper_id"]) for p in read_jsonl(EXAMPLE_PAPERS)}
    cats = sorted({p["domain"]["code"] for p in evals})
    rng = random.Random(args.seed)
    got, seen = [], set()
    for k, cat in enumerate(cats, 1):
        kept = []
        for attempt in range(3):
            start = 0 if attempt == 2 else rng.randint(0, 3000 if attempt == 0 else 300)
            try:
                rows, total = query(cat, start, args.per_cat * 3)
            except Exception as e:  # 네트워크 오류는 그 분야만 건너뛴다
                print(f"  {cat}: 오류 {e}")
                rows, total = [], 0
            time.sleep(3)
            for r in rows:
                n = len(r["abstract"].split())
                if r["paper_id"] in banned or r["paper_id"] in seen or not 60 <= n <= 400:
                    continue
                kept.append(r)
                seen.add(r["paper_id"])
                if len(kept) >= args.per_cat:
                    break
            if len(kept) >= args.per_cat:
                break
        got += kept
        print(f"[{k}/{len(cats)}] {cat}: {len(kept)}편 (누적 {len(got)})", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        for r in got:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    overlap = sum(r["paper_id"] in banned for r in got)
    print(f"\n{len(got)}편 → {args.out}  (평가셋과 겹치는 ID {overlap}개)")


if __name__ == "__main__":
    main()

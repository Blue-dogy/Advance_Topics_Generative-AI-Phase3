"""통계 기억: 채점 피드백에서 "어떤 표현이 정답이 되는지"를 배워 후보 순서를 다시 매긴다.

에이전트의 관찰 → 갱신 단계에 해당한다. 기억에는 특징의 가중치만 들어가고 논문 ID나 정답 위치는 들어가지 않는다.
피드백은 A 절반(feedback_exp/labels_A.json)에서만 쓴다. B 절반은 점수 측정용으로 남긴다.

--llm 으로 4B 모델이 고른 결과(runs/<이름>/picks.jsonl)를 주면 "모델이 몇 번째로 골랐는지"가 특징으로 들어간다.
  모델의 판단이 사전 판단이 되고 피드백이 그것을 고친다. 피드백이 없으면(가중치가 모두 0) 모델이 고른 순서 그대로 나온다.

    python task1/memory.py cv                                             # 기억만: A 안에서 5겹 교차검증
    python task1/memory.py cv --llm runs/agent_student --curve            # 모델만 / 기억만 / 모델 + 기억, 피드백 양별
    python task1/memory.py train --out weights/memory.json
    python task1/memory.py train --llm runs/agent_student --out weights/memory_llm.json
    python task1/memory.py rerank --memory weights/memory_llm.json --out agent_stu_mem     # --llm 은 기억 파일에 적힌 것을 쓴다
    → python task1/run_agent.py --split eval --mode llm --name agent_stu_mem --fill-from runs/base_v2/submission_fixed.jsonl
"""
import argparse
import json
import math
import random
import re
from collections import defaultdict
from functools import lru_cache

from candidates import ranked
from common import EVAL_PAPERS, ROOT, read_jsonl

LABELS = ROOT / "feedback_exp" / "labels_A.json"
K = 10
MAX_CANDS = 40  # run_agent.py --max-cands 기본값과 같아야 모델이 고른 번호가 맞는다
WORD = re.compile(r"[a-z0-9'-]+")


def feats(text, start, ctype=""):
    w = WORD.findall(text.lower())
    f = {"b"}
    for x in w:
        f.add("w:" + x)
        if len(x) > 4:
            f.add("s:" + x[-3:])
    for a, b in zip(w, w[1:]):
        f.add(f"g:{a}_{b}")
    if w:
        f |= {"f:" + w[0], "l:" + w[-1], f"fl:{w[0]}_{w[-1]}"}
    f |= {f"n:{min(len(w), 8)}", f"c:{min(len(text) // 5, 12)}", f"p:{min(start // 300, 8)}"}
    if ctype:
        f.add("t:" + ctype)
    return f


def load_llm(run_dirs):
    """[{논문 ID: [고른 후보 번호(1부터), ...]}, ...] — run 폴더마다 하나."""
    out = []
    for r in run_dirs or []:
        path = ROOT / r / "picks.jsonl" if not str(r).endswith(".jsonl") else ROOT / r
        out.append({row["paper_id"]: [i for i in row["picks"] if isinstance(i, int)]
                    for row in read_jsonl(path) if row.get("error") is None})
    return out


def llm_feats(pid, idx, llms):
    """후보 번호 idx(1부터, 후보 목록에 없으면 None)에 대한 모델 쪽 특징."""
    if not llms:
        return set()
    if idx is None:
        return {"L:na"}
    f, votes = set(), 0
    for k, run in enumerate(llms):
        picks = run.get(pid, [])
        if idx in picks:
            votes += 1
            f |= {f"L{k}:in", f"L{k}:r{min(picks.index(idx) // 2, 4)}"}  # 순위를 2개씩 묶음
        else:
            f.add(f"L{k}:out")
    f.add(f"Lv:{votes}")
    return f


def llm_pos(pid, idx, llms):
    """동점일 때 쓰는 순서: 첫 번째 run에서 고른 순위, 안 골랐으면 뒤로."""
    picks = llms[0].get(pid, []) if llms else []
    return picks.index(idx) if idx in picks else K + idx


def train(rows, epochs=20, seed=0, l2=1e-5):
    """rows: [(특징 집합, 인정 점수 0~1)] → {특징: 가중치}. 로지스틱 회귀 (확률적 경사 하강)."""
    w = defaultdict(float)
    rng = random.Random(seed)
    rows = list(rows)
    for ep in range(epochs):
        lr = 0.3 / (1 + ep * 0.3)
        rng.shuffle(rows)
        for x, y in rows:
            z = sum(w[i] for i in x)
            g = 1 / (1 + math.exp(-max(-30, min(30, z)))) - y
            for i in x:
                w[i] -= lr * (g + l2 * w[i])
    return dict(w)


def score(w, f):
    return sum(w.get(i, 0.0) for i in f)


@lru_cache(maxsize=None)
def _cands(abstract):
    return ranked(abstract)[:MAX_CANDS]


def load():
    d = json.loads(LABELS.read_text(encoding="utf-8"))
    papers = {p["paper_id"]: p for p in read_jsonl(EVAL_PAPERS)}
    return d, papers


def labeled_rows(d, papers, pids, llms=()):
    """라벨이 있는 표현 → 학습 줄. 후보 목록에 있는 표현이면 후보 유형과 모델 쪽 특징도 쓴다."""
    rows = []
    for pid in pids:
        cands = _cands(papers[pid]["abstract"])
        at = {(c["start"], c["end"]): (i + 1, c["type"]) for i, c in enumerate(cands)}
        for s, e, credit, _, text, _ in d["papers"][pid]["items"]:
            idx, ctype = at.get((s, e), (None, ""))
            rows.append((feats(text, s, ctype) | llm_feats(pid, idx, llms), credit))
    return rows


def order(w, pid, cands, llms=()):
    """후보를 기억 점수 순으로. 동점이면 모델이 고른 순서, 그다음 규칙 우선순위."""
    sc = [(-score(w, feats(c["text"], c["start"], c["type"]) | llm_feats(pid, i + 1, llms)),
           llm_pos(pid, i + 1, llms), i + 1) for i, c in enumerate(cands)]
    return [i for *_, i in sorted(sc)]


def take(cands, idx):
    """run_agent의 병합처럼 겹치는 표현은 건너뛰고 앞에서 K개."""
    out = []
    for i in idx:
        c = cands[i - 1]
        if any(c["start"] < o["end"] and o["start"] < c["end"] for o in out):
            continue
        out.append(c)
        if len(out) == K:
            break
    return out


def cmd_cv(args):
    d, papers = load()
    llms = load_llm(args.llm)
    pids = sorted(d["papers"])
    random.Random(1).shuffle(pids)
    folds = [pids[i::args.folds] for i in range(args.folds)]
    sizes = [0, 10, 25, 50, 100, 0] if args.curve else [args.train_papers]  # 뒤의 0 = 전부
    if args.curve:
        sizes[0] = -1  # -1 = 피드백 없음
    variants = [("기억만", ())] + ([("모델 + 기억", llms)] if llms else [])
    print(f"A {len(pids)}편 {args.folds}겹 교차검증 · 라벨 없는 후보는 0점으로 셈 (하한)"
          + (f" · 모델 결과 {len(llms)}개: {', '.join(map(str, args.llm))}" if llms else ""))
    header = "학습 논문 수 | 규칙 순서 | " + ("모델만 | " if llms else "") + " | ".join(n for n, _ in variants) + " | 상한"
    print(header)
    for size in sizes:
        tot = defaultdict(float)
        for k, test in enumerate(folds):
            tr = [p for j, f in enumerate(folds) if j != k for p in f]
            tr = [] if size == -1 else tr[:size] if size else tr
            ws = {name: train(labeled_rows(d, papers, tr, ll)) if tr else {} for name, ll in variants}
            for pid in test:
                cands = _cands(papers[pid]["abstract"])
                lab = {(s, e): c for s, e, c, *_ in d["papers"][pid]["items"]}
                val = lambda got: sum(lab.get((c["start"], c["end"]), 0) for c in got)
                n = len(cands)
                tot["gold"] += d["papers"][pid]["gold"]
                tot["규칙 순서"] += val(take(cands, list(range(1, n + 1))))
                if llms:
                    tot["모델만"] += val(take(cands, sorted(range(1, n + 1), key=lambda i: llm_pos(pid, i, llms))))
                for name, ll in variants:
                    tot[name] += val(take(cands, order(ws[name], pid, cands, ll)))
                best = sorted(range(1, n + 1), key=lambda i: -lab.get((cands[i - 1]["start"], cands[i - 1]["end"]), 0))
                tot["상한"] += val(take(cands, best))
        cols = ["규칙 순서"] + (["모델만"] if llms else []) + [n for n, _ in variants] + ["상한"]
        label = "0 (피드백 없음)" if size == -1 else str(len(tr))
        print(f"{label} | " + " | ".join(f"{100 * tot[c] / tot['gold']:.1f}" for c in cols))


def cmd_train(args):
    d, papers = load()
    llms = load_llm(args.llm)
    w = train(labeled_rows(d, papers, sorted(d["papers"]), llms))
    w = {k: round(v, 4) for k, v in w.items() if abs(v) >= 0.01}
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"note": "통계 기억: 특징 가중치만 (논문 ID·정답 위치 없음). A 절반 피드백으로 학습.",
                               "train_papers": len(d["papers"]), "llm": [str(x) for x in args.llm or []],
                               "weights": w}, ensure_ascii=False), encoding="utf-8")
    print(f"학습 논문 {len(d['papers'])}편 · 특징 {len(w)}개 → {out}")
    if llms:
        print("모델 쪽 특징의 가중치:", {k: v for k, v in sorted(w.items()) if k.startswith("L")})


def cmd_rerank(args):
    mem = json.loads((ROOT / args.memory).read_text(encoding="utf-8"))
    w = mem["weights"]
    llms = load_llm(mem.get("llm"))
    papers = read_jsonl(args.papers or EVAL_PAPERS)
    out_dir = ROOT / "runs" / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "picks.jsonl", "w", encoding="utf-8") as f:
        for p in papers:
            cands = _cands(p["abstract"])
            idx = order(w, p["paper_id"], cands, llms)[: 2 * K]
            f.write(json.dumps({"paper_id": p["paper_id"], "picks": idx, "error": None}) + "\n")
    cfg = {k: v for k, v in vars(args).items() if k != "fn"}
    (out_dir / "memory_config.json").write_text(json.dumps({**cfg, "llm": mem.get("llm", [])}, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    print(f"{len(papers)}편 → runs/{args.out}/picks.jsonl" + (f" (모델 결과 {mem['llm']} 사용)" if llms else " (기억만)"))
    print(f"다음: python task1/run_agent.py --split eval --mode llm --name {args.out} --fill-from ...")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("cv")
    a.add_argument("--folds", type=int, default=5)
    a.add_argument("--train-papers", type=int, default=0, help="학습 논문 수 제한 (0 = 전부)")
    a.add_argument("--curve", action="store_true", help="피드백 양별 (0, 10, 25, 50, 100, 전부)")
    a.add_argument("--llm", nargs="*", help="모델이 고른 run 폴더들 (첫 번째가 주 모델)")
    a.set_defaults(fn=cmd_cv)
    a = sub.add_parser("train")
    a.add_argument("--out", default="weights/memory.json")
    a.add_argument("--llm", nargs="*")
    a.set_defaults(fn=cmd_train)
    a = sub.add_parser("rerank")
    a.add_argument("--memory", default="weights/memory.json")
    a.add_argument("--papers")
    a.add_argument("--out", required=True)
    a.set_defaults(fn=cmd_rerank)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

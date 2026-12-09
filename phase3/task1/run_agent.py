"""트랙 B 실행: 코드 후보 → (선택) 4B 모델이 번호로 고르기 → 코드 문제 → 검사 → 제출 파일.

모드:
  --mode rules   LLM 없이 후보 우선순위대로 10개 (GPU 필요 없음)
  --mode llm     후보 목록을 번호로 보여 주고 4B 모델이 최대 10개를 고른다.
                 모델이 고른 번호만 쓰므로 원문에 없는 표현이 나올 수 없다. 모자라면 우선순위로 채운다.

선택 옵션 (docs/EXPERIMENTS.md 참고):
  --prompt base|guide|cot   고르기 프롬프트 (base = 5~11번)
  --temperature 0.7 --seed N self-consistency 표본 하나 (vote.py로 모은다)
  --variants N              뒤쪽 N자리를 겹침 변형(in which → which 등)으로 바꾼다
  --base-url                교사 모델 서버(증류용)나 학생 모델 서버를 가리킨다
  --papers                  평가셋 대신 다른 초록 파일 (증류 교사를 외부 초록에 돌릴 때)
  --fill-from               후보가 10개보다 적은 논문은 이전 실행의 표현으로 빈칸을 채운다.
  --pool-from               (6번에서 손해 확인, 쓰지 않음) 이전 실행 표현을 후보 목록에 붙인다.

runs/<name>/picks.jsonl 이 이미 있으면 그 논문은 다시 고르지 않는다 → 고른 결과를 복사해 와서
후처리(--variants 등)만 바꾼 제출 파일을 GPU 없이 만들 수 있다.

사용:
    python task1/run_agent.py --split eval --name agent_rules --mode rules
    python task1/run_agent.py --split eval --name agent_llm --mode llm --workers 4         --fill-from runs/base_v2/submission_fixed.jsonl
"""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from candidates import filler, ranked
from common import EVAL_PAPERS, EXAMPLE_PAPERS, ROOT, locate, read_jsonl, write_jsonl
from llm import LLMError, chat
from questions import build_question
from validate import check_question

K = 10

PICK_SYSTEM = "You help Korean graduate students learn the English used in research papers."
# base: 5~11번 제출에 쓴 프롬프트 (그대로 둔다)
BASE_INSTRUCTIONS = """Below is a paper abstract and a numbered list of candidate expressions taken from it.
Choose up to 10 candidates that are most worth learning for writing research papers in English.

Prefer, in this order:
1. grammar patterns (relative words, participle clauses, passive or modal forms, comparison, to-infinitive patterns)
2. word + preposition patterns and phrasal verbs that are reusable in any field
3. discourse markers and rhetorical frames that introduce a claim or a result

Avoid candidates that are very generic or only make sense for this topic.
Return the chosen numbers, most valuable first."""
# guide: 일반 원칙을 더 구체적으로 (짧은 표현, 한 단어 기능어도 가치 있음, 주제 묘사 금지)
GUIDE_INSTRUCTIONS = BASE_INSTRUCTIONS.replace(
    "Avoid candidates that are very generic or only make sense for this topic.",
    """Guidelines:
- Short expressions (1-3 words) are usually better than long ones.
- A single relative or linking word (e.g. a relative pronoun or a contrast word) is a valid and valuable pick.
- Pick expressions a student could reuse unchanged in a paper on a completely different subject.
- Do not pick phrases whose meaning depends on this paper's topic or technical terms.""")
# cot: 두 단계 (Kojima et al., 2022 방식). 1단계는 형식 없이 짧게 생각만, 2단계에서 그 생각을 보고 번호를 JSON으로.
# (생각을 JSON 안에 쓰게 했더니 4B 모델이 멈추지 않고 길게 써서 대부분 잘렸다 → 분리)
COT_INSTRUCTIONS = GUIDE_INSTRUCTIONS.replace(
    "Return the chosen numbers, most valuable first.",
    """Do not choose yet. First think briefly: in at most 3 short sentences, say which kinds of candidates here are
general-purpose grammar or academic-writing patterns and which are topic-specific. Do not list numbers.""")
COT_ANSWER = "Now choose up to 10 candidates. Return the chosen numbers, most valuable first."

PROMPTS = {"base": BASE_INSTRUCTIONS, "guide": GUIDE_INSTRUCTIONS, "cot": COT_INSTRUCTIONS}
PICK_SCHEMA = {
    "type": "object",
    "properties": {"picks": {"type": "array", "items": {"type": "integer"}, "maxItems": K}},
    "required": ["picks"],
    "additionalProperties": False,
}
def pick_messages(paper, cands, prompt="base"):
    listing = "\n".join(f"{i}. {c['text']}" for i, c in enumerate(cands, 1))
    return [{"role": "system", "content": PICK_SYSTEM},
            {"role": "user", "content": f"{PROMPTS[prompt]}\n\nAbstract:\n{paper['abstract']}\n\n"
                                        f"Candidates:\n{listing}"}]


def merge(paper, cands, picks, fill_qs, extra=()):
    """고른 번호 → 나머지 후보(우선순위) → 이전 실행 표현 → 빈칸 채우기 전용 후보 순으로 10개까지.

    반환: (문항 목록, 위치가 겹쳐서 빠진 후보 [(text, type)]) — 뒤의 것은 겹침 변형(--variants)에 쓴다.
    """
    abstract = paper["abstract"]
    chosen, used_spans, texts, overlapped = [], [], set(), []

    def add(expr, ctype, question=None):
        span = locate(abstract, expr)
        if span is None or expr.lower() in texts or len(chosen) >= K:
            return
        if any(span[0] < e and s < span[1] for s, e in used_spans):
            overlapped.append((expr, ctype))
            return
        q = question or build_question(expr, ctype, paper["paper_id"])
        checks, _ = check_question(abstract, q)
        if not all(checks.values()):
            q = build_question(expr, ctype, paper["paper_id"])
            if not all(check_question(abstract, q)[0].values()):
                return
        chosen.append(q)
        used_spans.append(span)
        texts.add(expr.lower())

    for i in picks:
        if isinstance(i, int) and 1 <= i <= len(cands):
            add(cands[i - 1]["text"], cands[i - 1]["type"])
    for c in cands:
        add(c["text"], c["type"])
    for q in fill_qs:
        expr = q.get("expression_text", "")
        if 1 <= len(expr.split()) <= 3:
            add(expr, "", q)
    for c in extra:
        add(c["text"], c["type"])
    return chosen, overlapped


# 겹침 변형: 같은 자리의 표현을 다른 길이로 한 번 더 낸다 (채점은 정답 하나에 제출 하나, 겹침 허용).
LEAD_DROP = {"we", "it", "this", "these", "our", "they", "is", "are", "was", "were", "be", "been", "has",
             "have", "had", "can", "could", "may", "might", "will", "would", "should", "must", "the", "a", "an"}
PREP_WORDS = {"in", "of", "on", "at", "by", "for", "with", "from", "to", "into", "through", "over", "under",
              "between", "among", "within", "upon", "via"}
SINGLE_REL = {"which", "whose", "whom", "where", "whereby", "wherein", "whether", "who"}


def short_forms(expr, abstract):
    """표현 하나에서 나올 수 있는 다른 길이의 형태 (원문에 그대로 있는 것만)."""
    words = expr.split()
    low = [w.lower().strip(",.;:") for w in words]
    out = []
    # (가) 앞의 대명사·조동사·관사 떼기: We show that → show that, is able to → able to
    i = 0
    while i < len(words) - 1 and low[i] in LEAD_DROP:
        i += 1
    if i:
        out.append(" ".join(words[i:]))
    # (나) 전치사 + 관계사 → 관계사만: in which → which
    for w, lw in zip(words, low):
        if lw in SINGLE_REL and len(words) > 1:
            out.append(w.strip(",.;:"))
    # (다) 관계사 한 단어 → 앞 전치사까지: which → in which
    if len(words) == 1 and low[0] in SINGLE_REL:
        span = locate(abstract, expr)
        if span:
            before = abstract[: span[0]].split()
            if before and before[-1].lower() in PREP_WORDS:
                out.append(f"{before[-1]} {expr}")
    return [v for v in out if v and locate(abstract, v)]


def add_variants(paper, chosen, overlapped, n):
    """뒤쪽 n자리를 겹침 변형으로 바꾼다 (모자란 논문은 빈자리도 채운다)."""
    if n <= 0:
        return chosen
    abstract, pid = paper["abstract"], paper["paper_id"]
    base = chosen[: max(0, K - n)] if len(chosen) > K - n else chosen
    texts = {q["expression_text"].lower() for q in base}
    pool = []
    for q in base:  # 앞에 고른 것(가장 가치 있다고 본 것)부터
        pool += [(v, "") for v in short_forms(q["expression_text"], abstract)]
    pool += overlapped
    out = list(base)
    for expr, ctype in pool:
        if len(out) >= K:
            break
        if expr.lower() in texts or not locate(abstract, expr):
            continue
        q = build_question(expr, ctype, pid)
        if not all(check_question(abstract, q)[0].values()):
            continue
        out.append(q)
        texts.add(expr.lower())
    # 변형이 모자라면 원래 문항으로 다시 채운다
    for q in chosen:
        if len(out) >= K:
            break
        if q["expression_text"].lower() not in texts:
            out.append(q)
            texts.add(q["expression_text"].lower())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["example", "eval"], default="eval")
    ap.add_argument("--papers", help="평가셋 대신 이 초록 파일로 (증류용 외부 초록 data/external_papers.jsonl 등)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--mode", choices=["rules", "llm"], default="rules")
    ap.add_argument("--fill-from", help="이전 제출 파일 (후보가 모자란 논문 채우기)")
    ap.add_argument("--pool-from", help="이전 제출 파일의 짧은 표현을 후보 목록에 추가")
    ap.add_argument("--max-cands", type=int, default=40, help="LLM에 보여 줄 후보 수")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--base-url", default="http://127.0.0.1:1235/v1")
    ap.add_argument("--model", default="qwen3-4b-instruct-2507")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt", choices=sorted(PROMPTS), default="base",
                    help="base: 5~11번 · guide: 일반 원칙 추가 · cot: guide + 짧은 생각 먼저")
    ap.add_argument("--temperature", type=float, default=0.0, help="self-consistency 표본은 0.7 등")
    ap.add_argument("--variants", type=int, default=0, help="뒤쪽 N자리를 겹침 변형(다른 길이)으로")
    args = ap.parse_args()

    papers = read_jsonl(args.papers if args.papers else EXAMPLE_PAPERS if args.split == "example" else EVAL_PAPERS)
    if args.limit:
        papers = papers[: args.limit]
    fill = {}
    if args.fill_from:
        fill = {r["paper_id"]: r.get("questions", []) for r in read_jsonl(args.fill_from)}

    out_dir = ROOT / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")
    pool = {r["paper_id"]: r.get("questions", []) for r in read_jsonl(args.pool_from)} if args.pool_from else {}
    cands = {}
    for p in papers:
        cs = ranked(p["abstract"])
        texts = {c["text"].lower() for c in cs}
        for q in pool.get(p["paper_id"], []):
            expr = q.get("expression_text", "")
            span = locate(p["abstract"], expr)
            if span and 1 <= len(expr.split()) <= 4 and expr.lower() not in texts:
                cs.append({"text": expr, "start": span[0], "end": span[1], "type": "pool", "prio": 5})
                texts.add(expr.lower())
        cands[p["paper_id"]] = cs[: args.max_cands]
    n_c = sum(len(v) for v in cands.values())
    n_pool = sum(c["type"] == "pool" for v in cands.values() for c in v)
    print(f"후보 논문당 {n_c / len(papers):.1f}개 (그중 이전 실행 표현 {n_pool / len(papers):.1f}개)")

    picks = {}
    if args.mode == "llm":
        raw_path = out_dir / "picks.jsonl"
        if raw_path.exists():
            picks = {r["paper_id"]: r["picks"] for r in read_jsonl(raw_path) if r.get("error") is None}
        todo = [p for p in papers if p["paper_id"] not in picks and cands[p["paper_id"]]]
        print(f"LLM 선택: {len(papers)}편 중 이미 끝남 {len(papers) - len(todo)}편 · 이번에 실행 {len(todo)}편")
        lock = threading.Lock()
        cot = args.prompt == "cot"

        def run_one(p):
            t0, err, got, why, text, finish = time.time(), None, [], None, "", None
            msgs = pick_messages(p, cands[p["paper_id"]], args.prompt)
            try:
                if cot:  # 1단계: 짧게 생각 (형식 없음, 잘려도 괜찮다)
                    why, _, _ = chat(msgs, base_url=args.base_url, model=args.model,
                                     temperature=args.temperature, max_tokens=200, seed=args.seed)
                    msgs = msgs + [{"role": "assistant", "content": why},
                                   {"role": "user", "content": COT_ANSWER}]
                text, finish, _ = chat(msgs, base_url=args.base_url, model=args.model,
                                       temperature=args.temperature, max_tokens=200, schema=PICK_SCHEMA,
                                       seed=args.seed)
                got = json.loads(text).get("picks", [])
            except (LLMError, json.JSONDecodeError, AttributeError) as e:
                err = str(e)[:300]
            row = {"paper_id": p["paper_id"], "picks": got, "error": err, "seconds": round(time.time() - t0, 2)}
            if why is not None:
                row["reasoning"] = why
            if err:  # 원인 확인용: 끝난 이유와 출력 앞부분
                row["finish_reason"], row["raw_head"] = finish, text[:300]
            with lock:
                with open(raw_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return row

        failed = 0
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = [ex.submit(run_one, p) for p in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                row = fut.result()
                failed += row["error"] is not None
                if row["error"] is None:
                    picks[row["paper_id"]] = row["picks"]
                if i % 50 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)}  오류 {failed}", flush=True)
        if failed:
            print(f"⚠ 오류 {failed}편은 우선순위로 채움. 같은 명령을 다시 실행하면 그 논문만 다시 고른다.")

    rows, n_q, from_fill, short, n_var = [], 0, 0, 0, 0
    for p in papers:
        qs, overlapped = merge(p, cands[p["paper_id"]], picks.get(p["paper_id"], []),
                               fill.get(p["paper_id"], []), filler(p["abstract"]))
        before = {q["expression_text"].lower() for q in qs}
        qs = add_variants(p, qs, overlapped, args.variants)
        n_var += sum(q["expression_text"].lower() not in before for q in qs)
        cand_texts = {c["text"].lower() for c in cands[p["paper_id"]]}
        from_fill += sum(q["expression_text"].lower() not in cand_texts for q in qs)
        short += len(qs) < K
        n_q += len(qs)
        rows.append({"paper_id": p["paper_id"], "questions": qs})
    write_jsonl(out_dir / "submission.jsonl", rows)
    print(f"\n제출 파일: {out_dir / 'submission.jsonl'}  ({len(rows)}편, 문항 {n_q}개, 논문당 {n_q/len(rows):.2f}개)")
    print(f"  후보 밖에서 온 문항 {from_fill}개 · 겹침 변형 {n_var}개 · 10개 미만 논문 {short}편")
    print(f"검사: python task1/validate.py {out_dir / 'submission.jsonl'} --split {args.split}")


if __name__ == "__main__":
    main()

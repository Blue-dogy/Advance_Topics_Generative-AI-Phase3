"""기준선 실행: 논문마다 LLM을 한 번 부르고 그 출력을 그대로 제출 파일로 만든다.

예:
    # 예시 논문 2편 (로컬 채점 가능)
    python task1/run_baseline.py --split example --name base_ex
    # 평가셋 50편만 무작위로 (개발용)
    python task1/run_baseline.py --split eval --limit 50 --name base_50 --workers 2
    # 평가셋 전체, 끊기면 같은 명령으로 이어서 실행
    python task1/run_baseline.py --split eval --name base_full --workers 4
    # 서버 없이 흐름만 시험
    python task1/run_baseline.py --split example --name fake --fake

결과: runs/<name>/
    raw.jsonl          논문별 LLM 원문 출력 (한 편 끝날 때마다 바로 기록 → 이어서 실행 가능)
    submission.jsonl   사이트에 올리는 파일
    config.json        실행 설정
"""
import argparse
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from common import EVAL_PAPERS, EXAMPLE_PAPERS, ROOT, read_jsonl, write_jsonl
from llm import LLMError, chat
from prompts import PROMPTS, SCHEMA

MAX_QUESTIONS = 10


def select_papers(args):
    papers = read_jsonl(EXAMPLE_PAPERS if args.split == "example" else EVAL_PAPERS)
    if args.ids:
        wanted = [line.strip() for line in open(args.ids, encoding="utf-8") if line.strip()]
        by_id = {p["paper_id"]: p for p in papers}
        return [by_id[i] for i in wanted if i in by_id]
    if args.limit:
        papers = random.Random(args.seed).sample(papers, min(args.limit, len(papers)))
    return papers


def fake_llm(paper):
    """서버 없이 흐름을 시험하는 가짜 LLM: '단어 + 전치사'를 정규식으로 뽑는다."""
    preps = ["of", "to", "with", "for", "from", "by", "in", "on"]
    found = []
    for m in re.finditer(r"\b([A-Za-z]{4,} (of|to|with|from))\b", paper["abstract"]):
        if m.group(1) not in [q["expression_text"] for q in found]:
            ans = m.group(2)
            found.append({"expression_text": m.group(1), "answer": ans,
                          "distractors": [p for p in preps if p != ans][:3]})
    return json.dumps({"questions": found[:5]}), "stop", {}


def parse(text):
    """스키마를 강제해도 깨질 수 있으니 실패를 기록하고 넘어간다 (기준선은 고치지 않음)."""
    try:
        data = json.loads(text)
        qs = data.get("questions", [])
        return qs if isinstance(qs, list) else [], None
    except json.JSONDecodeError as e:
        return [], f"PARSE_ERROR: {e}"


def to_submission_question(paper_id, q):
    """LLM 출력(정답 + 오답 3개)을 제출 형식(options 4개 + answer_id)으로 바꾼다.

    정답 위치는 논문·표현으로 고정한 난수로 섞는다 (항상 0번이 정답이 되지 않게).
    """
    answer = str(q.get("answer", ""))
    options = [answer] + [str(d) for d in list(q.get("distractors", []))[:3]]
    rng = random.Random(f"{paper_id}|{q.get('expression_text', '')}")
    order = list(range(len(options)))
    rng.shuffle(order)
    shuffled = [options[i] for i in order]
    return {"expression_text": str(q.get("expression_text", "")), "options": shuffled,
            "answer_id": order.index(0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["example", "eval"], default="example")
    ap.add_argument("--name", required=True, help="runs/<name> 폴더 이름")
    ap.add_argument("--limit", type=int, help="무작위로 N편만")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ids", help="paper_id 목록 파일 (한 줄에 하나)")
    ap.add_argument("--base-url", default="http://127.0.0.1:1235/v1", help="Phase 3 전용 서버 (Qwen3-4B)")
    ap.add_argument("--model", default="qwen3-4b-instruct-2507", help="기록용 이름 (llama-server는 무시)")
    ap.add_argument("--workers", type=int, default=1, help="동시 요청 수 (llama-server -np 이하)")
    ap.add_argument("--temperature", type=float, default=0.0, help="재현성을 위해 기본 0")
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--prompt", choices=sorted(PROMPTS), default="v1", help="v1: 예시 1편 few-shot (첫 제출) · v2: 예시 없음")
    ap.add_argument("--no-schema", action="store_true", help="JSON 스키마 강제 끄기 (비교용)")
    ap.add_argument("--fake", action="store_true", help="서버 없이 가짜 LLM으로 흐름만 시험")
    ap.add_argument("--pad-all", action="store_true",
                    help="제출 파일에 split의 모든 논문을 넣고, 안 돌린 논문은 questions: [] (사이트 제출용)")
    args = ap.parse_args()

    out_dir = ROOT / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw.jsonl"
    (out_dir / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")

    papers = select_papers(args)
    # 서버 오류 없이 끝난 논문만 건너뛴다 (오류 난 논문은 다시 실행)
    # 파싱 실패도 다시 실행 (temperature 0이면 같은 답이 나오므로 --max-tokens를 늘려서 돌린다)
    done = ({r["paper_id"] for r in read_jsonl(raw_path) if not r["error"] and not parse(r["text"])[1]}
            if raw_path.exists() else set())
    todo = [p for p in papers if p["paper_id"] not in done]
    print(f"선택 {len(papers)}편 · 이미 끝남 {len(papers) - len(todo)}편 · 이번에 실행 {len(todo)}편")

    lock = threading.Lock()

    def run_one(paper):
        t0 = time.time()
        try:
            if args.fake:
                text, finish, usage = fake_llm(paper)
            else:
                text, finish, usage = chat(PROMPTS[args.prompt](paper), base_url=args.base_url, model=args.model,
                                           temperature=args.temperature, max_tokens=args.max_tokens,
                                           schema=None if args.no_schema else SCHEMA, seed=args.seed)
            error = None
        except LLMError as e:
            text, finish, usage, error = "", None, {}, f"LLM_ERROR: {e}"
        row = {"paper_id": paper["paper_id"], "text": text, "finish_reason": finish, "usage": usage,
               "error": error, "seconds": round(time.time() - t0, 2)}
        with lock:  # 한 편 끝날 때마다 바로 기록
            with open(raw_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    failed = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(run_one, p) for p in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            failed += bool(row["error"])
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  마지막 {row['seconds']}s  오류 {failed}", flush=True)
    if failed:
        print(f"⚠ 서버 오류 {failed}편: 같은 명령을 다시 실행하면 그 논문만 다시 돌린다.")

    # 제출 파일 만들기 (raw의 마지막 기록 기준)
    raw = {r["paper_id"]: r for r in read_jsonl(raw_path)}
    base = read_jsonl(EXAMPLE_PAPERS if args.split == "example" else EVAL_PAPERS) if args.pad_all else papers
    rows, parse_errors = [], 0
    for p in base:
        r = raw.get(p["paper_id"])
        qs, err = parse(r["text"]) if r and not r["error"] else ([], None)
        parse_errors += bool(err)
        rows.append({"paper_id": p["paper_id"],
                     "questions": [to_submission_question(p["paper_id"], q) for q in qs[:MAX_QUESTIONS]
                                   if isinstance(q, dict)]})
    write_jsonl(out_dir / "submission.jsonl", rows)
    n_q = sum(len(r["questions"]) for r in rows)
    print(f"\n제출 파일: {out_dir / 'submission.jsonl'}  ({len(rows)}편, 문항 {n_q}개, 파싱 실패 {parse_errors}편)")
    print(f"검사:  python task1/validate.py {out_dir / 'submission.jsonl'} --split {args.split}")
    if args.split == "example":
        print(f"채점:  python task1/score_task1.py {out_dir / 'submission.jsonl'} --detail")
        print("  (주의: 0911.3369는 프롬프트의 예시라 점수가 부풀려진다. 1109.3182 점수를 본다)")


if __name__ == "__main__":
    sys.exit(main())

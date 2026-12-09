"""PaperLingo Task 1 공통 도구.

- 논문 데이터 읽기
- 초록에서 표현 위치 찾기 (단어 경계가 맞는 첫 출현)
- 부분 점수(match credit) 계산과 표현 짝짓기

채점 규칙은 사이트의 "점수 측정 방법" 페이지와 발표 PDF를 따라 다시 구현한 것이다.
서버 코드가 아니므로 기능어 목록 등 세부는 다를 수 있다 (self_test()로 공개 예시 4개를 확인).
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
EVAL_PAPERS = ROOT / "paperlingo-evaluation-papers.jsonl"
EXAMPLE_PAPERS = DATA / "example_papers.jsonl"
EXAMPLE_GOLD = DATA / "example_gold.jsonl"

# 기능어 가중치 0.3, 그 밖의 단어 1.0 (사이트 04 / PARTIAL CREDIT).
# 공개 예시를 맞추려면 "yet"도 기능어여야 한다 ("is yet to emerge" vs "yet to emerge" = 0.84).
FUNCTION_WORDS = set("""
a an the this that these those such
of in on at by for with from to into onto upon about above below over under
between among through throughout during before after since until within without
against along across around behind beyond toward towards via per than as like
and or but nor so yet either neither both whether if unless because although though
while whereas where when whenever wherever which who whom whose what whatever how why
not no
is am are was were be been being has have had having do does did done
can could may might must shall should will would ought
it its it's they them their theirs we us our ours i me my you your he him his she her
one ones there here then thus also too very only just even still already again
all any each every some many much more most few less least other another same
""".split())

FUNCTION_WEIGHT = 0.3
CONTENT_WEIGHT = 1.0

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['’\-][A-Za-z0-9]+)*")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def tokens(text):
    """[(word, start, end), ...]"""
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def weight(word):
    return FUNCTION_WEIGHT if word.lower() in FUNCTION_WORDS else CONTENT_WEIGHT


def locate(abstract, expression):
    """단어 경계가 맞는 첫 출현의 (start, end). 없으면 None. 대소문자 구분."""
    expression = expression.strip()
    if not expression:
        return None
    pattern = r"(?<![A-Za-z0-9])" + re.escape(expression) + r"(?![A-Za-z0-9])"
    m = re.search(pattern, abstract)
    return (m.start(), m.end()) if m else None


def token_positions(abstract, span):
    """span 안에 들어가는 초록 토큰의 번호 집합."""
    if span is None:
        return set()
    s, e = span
    return {i for i, (_, ts, te) in enumerate(tokens(abstract)) if ts >= s and te <= e}


def credit(abstract, submitted, reference):
    """같은 위치에서 겹친 단어 가중치 / 두 표현을 합친 단어 가중치."""
    if submitted.strip().lower() == reference.strip().lower():
        return 1.0
    sub_pos = token_positions(abstract, locate(abstract, submitted))
    ref_pos = token_positions(abstract, locate(abstract, reference))
    overlap = sub_pos & ref_pos
    if not overlap:
        return 0.0
    words = tokens(abstract)
    if len(overlap) == 1 and weight(words[next(iter(overlap))][0]) == FUNCTION_WEIGHT:
        return 0.0  # 기능어 하나만 겹치면 0점
    w = lambda idx: sum(weight(words[i][0]) for i in idx)
    return w(overlap) / w(sub_pos | ref_pos)


def match(abstract, submitted, references):
    """정답 하나에 제출 하나. 정확히 같은 것 먼저, 나머지는 부분 점수 합이 최대가 되게.

    반환: [(submitted_text, reference_text or None, credit), ...] (제출 순서)
    """
    from scipy.optimize import linear_sum_assignment
    import numpy as np

    # 중복 제출은 점수 없음 (먼저 나온 것만 살림)
    seen, subs = set(), []
    for s in submitted:
        key = s.strip().lower()
        subs.append((s, key in seen))
        seen.add(key)

    result = [[s, None, 0.0] for s, _ in subs]
    free_refs = list(range(len(references)))
    free_subs = []
    for i, (s, dup) in enumerate(subs):
        if dup:
            continue
        exact = next((j for j in free_refs if references[j].strip().lower() == s.strip().lower()), None)
        if exact is not None:
            result[i] = [s, references[exact], 1.0]
            free_refs.remove(exact)
        else:
            free_subs.append(i)

    if free_subs and free_refs:
        m = np.array([[credit(abstract, subs[i][0], references[j]) for j in free_refs] for i in free_subs])
        rows, cols = linear_sum_assignment(m, maximize=True)
        for r, c in zip(rows, cols):
            if m[r, c] > 0:
                result[free_subs[r]] = [subs[free_subs[r]][0], references[free_refs[c]], float(m[r, c])]
    return [tuple(x) for x in result]


def self_test():
    """사이트에 공개된 부분 점수 예시를 다시 계산한다."""
    cases = [
        ("This method is used to explore the data.", "is used to explore", "is used to", 0.62),
        ("The answer is yet to emerge from data.", "yet to emerge", "is yet to emerge", 0.84),
        ("It has been used in many studies.", "been used in", "has been used", 0.68),
        ("The value is obtained by measuring it.", "by measuring", "is obtained by", 0.00),
        ("The slope is close to that of the abundance.", "close to that of", "is close to that of", 0.86),
    ]
    ok = True
    for text, sub, ref, want in cases:
        got = round(credit(text, sub, ref), 2)
        mark = "OK " if abs(got - want) < 0.005 else "BAD"
        ok &= mark == "OK "
        print(f"{mark} submitted={sub!r:22} reference={ref!r:22} credit={got:.2f} (site {want:.2f})")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if self_test() else 1)

"""트랙 B ④ 문제 만들기: 표현 하나로 4지선다 빈칸 문제를 코드로 만든다 (LLM 없음).

채점 규칙(코드 검사)만 지키면 된다: 보기 4개, 정규화 후 서로 다름, 정답 보기가 표현 안에 그대로 있음.
오답의 교육적 품질은 채점하지 않지만, 같은 품사·같은 어형의 헷갈리는 보기를 고른다.

빈칸 고르기:
  전치사가 있으면 마지막 전치사 → 다른 전치사
  관계사·의문사 → 다른 관계사
  조동사 → 다른 조동사
  연결어(However 등) → 다른 연결어
  그 밖에는 첫 내용어 → 같은 어간의 다른 어형 (show → shows / showed / showing)
"""
import random
import re

from validate import norm

PREPS = ["of", "in", "on", "at", "by", "for", "with", "from", "to", "into", "about", "through", "over", "under",
         "between", "among", "within", "upon", "toward", "against", "across", "via", "as"]
RELATIVES = ["which", "where", "whose", "whom", "who", "that", "when", "what", "how", "whether", "whereby",
             "wherein", "whereas", "why"]
MODALS = ["can", "could", "may", "might", "must", "should", "will", "would", "cannot"]
AUX = ["is", "are", "was", "were", "be", "been", "has", "have", "had", "being"]
COMPARE = ["than", "then", "that", "as"]
CONJ = ["although", "whereas", "while", "because", "since", "unless", "despite", "though", "however", "therefore",
        "thus", "hence", "moreover", "furthermore", "consequently", "nevertheless", "whilst", "albeit"]
DISCOURSE = ["However", "Moreover", "Therefore", "Furthermore", "In addition", "In contrast", "As a result",
             "Nevertheless", "Consequently", "Instead", "Thus", "Hence", "Similarly", "In particular", "Finally",
             "Here", "Overall", "Indeed", "Specifically", "Meanwhile", "Conversely", "Likewise", "Alternatively"]
FALLBACK = ["of", "to", "for", "with", "in", "on", "by", "from", "at", "as", "into", "about", "that", "which"]

WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")


def word_variants(w):
    """같은 어간의 다른 어형 (규칙 활용 위주)."""
    lw = w.lower()
    stems = {lw}
    for suf, rep in (("ies", "y"), ("ied", "y"), ("ing", ""), ("ing", "e"), ("ed", ""), ("ed", "e"), ("es", ""),
                     ("s", ""), ("ly", ""), ("ion", "e"), ("ion", "")):
        if lw.endswith(suf) and len(lw) - len(suf) >= 3:
            stems.add(lw[: len(lw) - len(suf)] + rep)
    out = []
    for st in sorted(stems, key=len):
        cands = [st]
        if st.endswith("e"):
            cands += [st + "s", st + "d", st[:-1] + "ing"]
        elif st.endswith("y") and len(st) > 2 and st[-2] not in "aeiou":
            cands += [st[:-1] + "ies", st[:-1] + "ied", st + "ing"]
        else:
            cands += [st + "s", st + "ed", st + "ing"]
        out += cands
    seen, res = {lw}, []
    for c in out:
        if c not in seen and len(c) >= 2:
            seen.add(c)
            res.append(c)
    return res


def _match_case(src, word):
    if src[:1].isupper() and not word[:1].isupper():
        return word[:1].upper() + word[1:]
    return word


def choose_blank(expr, ctype=""):
    """(빈칸 문자열, 그 종류의 오답 후보 목록). 빈칸 문자열은 expr 안에 단어 경계로 들어 있다."""
    words = WORD_RE.findall(expr)
    low = [w.lower() for w in words]
    if ctype == "exist" and len(words) >= 2:  # there is / there exists → 동사 자리
        return words[1], ["is", "are", "was", "were", "exists", "exist", "remains", "has", "have", "be"]
    if ctype == "role" and "role" in low:  # play a key role in → in
        return words[-1], PREPS
    if ctype == "discourse" or expr in DISCOURSE:
        return expr, DISCOURSE
    for w, lw in zip(words, low):
        if lw in RELATIVES and lw != "that" and ctype in ("relative", ""):
            return w, RELATIVES
    if ctype == "comparison" and "than" in low:
        return words[low.index("than")], COMPARE
    for w, lw in zip(words, low):
        if lw in MODALS:
            return w, MODALS
    if ctype == "conj" and len(words) == 1:
        return words[0], CONJ
    preps = [i for i, lw in enumerate(low) if lw in PREPS]
    if preps and ctype not in ("rhetorical", "passive"):
        w = words[preps[-1]]
        return w, PREPS
    if ctype in ("rhetorical", "passive", "participle", "to_inf"):
        # 동사(내용어)를 빈칸으로: we show that → show
        skip = set(RELATIVES) | set(AUX) | set(PREPS) | {"we", "it", "our", "this", "the", "also", "not"}
        for w, lw in zip(words, low):
            if lw not in skip and len(lw) > 2:
                return w, None
    if preps:
        return words[preps[-1]], PREPS
    content = [w for w in words if w.lower() not in set(PREPS) | set(AUX) | {"the", "a", "an"}]
    w = content[0] if content else words[0]
    return w, None


def build_question(expr, ctype="", seed=""):
    """{"expression_text", "options", "answer_id"} — 항상 코드 검사를 통과하게 만든다."""
    blank, pool = choose_blank(expr, ctype)
    if pool is None:
        pool = word_variants(blank)
    seen = {norm(blank)}
    distractors = []
    rng = random.Random(f"{seed}|{expr}")
    pool = list(pool)
    rng.shuffle(pool)
    for cand in pool + FALLBACK + word_variants(blank) + ["none", "other", "such", "there"]:
        cand = _match_case(blank, cand)
        if norm(cand) in seen or not cand.strip():
            continue
        seen.add(norm(cand))
        distractors.append(cand)
        if len(distractors) == 3:
            break
    options = [blank] + distractors
    order = list(range(4))
    rng.shuffle(order)
    shuffled = [options[i] for i in order]
    return {"expression_text": expr, "options": shuffled, "answer_id": order.index(0)}


if __name__ == "__main__":
    for e, t in [("consistent with", "prep"), ("We show that", "rhetorical"), ("in which", "relative"),
                 ("However", "discourse"), ("can be used", "passive"), ("larger than", "comparison"),
                 ("suggesting that", "rhetorical"), ("Benefiting from", "prep"), ("whose", "relative"),
                 ("leading to", "participle"), ("is able to", "to_inf"), ("whereas", "conj")]:
        print(f"{e!r:20} {build_question(e, t, 'demo')}")

"""기준선(baseline) 프롬프트: 초록 하나에 LLM을 한 번 부르고 결과를 그대로 쓴다.

여기 들어간 정보는 모두 공개된 것만 쓴다.
- 과제 설명과 제출 규칙 (사이트 · 발표 PDF)
- 평가셋 정답의 종류 분포 (서버 /api/config 공개 통계: 문법 패턴이 가장 많음)
- 예시 논문 1편과 그 정답 (공개 예시)
"""
import json

SYSTEM = """You help Korean graduate students learn the English used in research papers.
From one paper abstract you pick short expressions worth learning and turn each into a fill-in-the-blank question."""

# 공개 예시 논문 0911.3369 (사이트에 정답이 공개된 2편 중 1편)
EXAMPLE_ABSTRACT = ("The dust surface density is mainly a function of the total (atomic and molecular) gas surface "
                    "density and galactocentric radius. The slope of the gas-to-dust ratio is close to that of the "
                    "oxygen abundance, suggesting that metallicity strongly affects the gas-to-dust ratio within this "
                    "galaxy. The exponential scale length of the radial profile for the CO J=(3-2) emission is "
                    "statistically identical to the scale length for the stellar continuum-subtracted 8 micron emission.")
EXAMPLE_OUTPUT = {"questions": [
    {"expression_text": "a function of", "answer": "of", "distractors": ["with", "for", "to"]},
    {"expression_text": "is close to that of", "answer": "of", "distractors": ["with", "for", "to"]},
    {"expression_text": "suggesting that", "answer": "that", "distractors": ["what", "which", "whom"]},
    {"expression_text": "identical to", "answer": "to", "distractors": ["with", "of", "for"]},
]}

INSTRUCTIONS = """Pick 3 to 10 expressions from the abstract that a learner should study, then make one question per expression.

What to pick (most common first):
- grammar patterns: relative words (where, whose, which), participle clauses, passive and modal forms (can be used), comparison (than that of), to-infinitive patterns (allow us to)
- discourse markers: However, therefore, In addition, As a result
- phrasal verbs and preposition patterns: consistent with, benefit from, lead to
- collocations and rhetorical frames: make assumptions about, suggesting that

Rules:
1. expression_text must be copied EXACTLY from the abstract: same words, same inflection, same capitalisation. Usually 1 to 5 words.
2. Do not pick technical terms, names, numbers or math.
3. Do not pick the same expression twice.
4. answer is the part of the expression that becomes the blank. It must appear inside expression_text exactly.
5. distractors are three wrong options a learner might confuse with the answer (same word class, e.g. other prepositions or other forms of the same verb). They must all differ from the answer and from each other.

Return JSON only."""

SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "maxItems": 10,
            "items": {
                "type": "object",
                "properties": {
                    "expression_text": {"type": "string"},
                    "answer": {"type": "string"},
                    "distractors": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3},
                },
                "required": ["expression_text", "answer", "distractors"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["questions"],
    "additionalProperties": False,
}


def baseline_messages(paper):
    """v1: 지시문 + 공개 예시 1편(few-shot). 첫 제출(base_full)에 쓴 버전."""
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{INSTRUCTIONS}\n\nExample abstract:\n{EXAMPLE_ABSTRACT}"},
        {"role": "assistant", "content": json.dumps(EXAMPLE_OUTPUT)},
        {"role": "user", "content": f"Abstract:\n{paper['abstract']}"},
    ]


# v2: 예시 베끼기 제거. base_full에서 원문에 없는 표현의 대부분이 예시 표현
# ("a function of", "suggesting that", "is close to that of")을 다른 논문에 그대로 쓴 것이었다.
# 그래서 예시 대화와 지시문 속 구체적인 표현을 모두 빼고, 유형 설명만 남긴다.
INSTRUCTIONS_V2 = """Pick 8 to 10 expressions from the abstract below that a learner should study, then make one question per expression.

What to pick (most common first):
- grammar patterns: relative words, participle clauses, passive or modal verb forms, comparison structures, to-infinitive patterns
- discourse markers that link sentences
- phrasal verbs and adjective/noun/verb + preposition patterns
- academic collocations and rhetorical frames that introduce a claim or result

Rules:
1. expression_text must be a span copied character by character from THIS abstract: same words, same inflection, same capitalisation.
2. Keep each expression SHORT: only the reusable pattern itself, usually 1 to 3 words, never more than 4. Do not include the subject, the object, topic nouns or the rest of the clause.
3. Never output a phrase that does not appear in this abstract, and never reuse phrases from these instructions.
4. Do not pick technical terms, topic words, names, numbers, units or math. A plain noun or adjective about the paper's topic is not a learning expression.
5. Do not pick the same expression twice.
6. answer is the part of the expression that becomes the blank. It must appear inside expression_text exactly.
7. distractors are three wrong options of the same word class as the answer. They must all differ from the answer and from each other.

Return JSON only."""


def baseline_messages_v2(paper):
    """v2: 예시 없음(zero-shot), 지시문에 구체 표현 없음."""
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{INSTRUCTIONS_V2}\n\nAbstract:\n{paper['abstract']}"},
    ]


PROMPTS = {"v1": baseline_messages, "v2": baseline_messages_v2}

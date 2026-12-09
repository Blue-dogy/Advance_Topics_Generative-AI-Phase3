# Phase 3 Task 1 — 성능 향상 실험 노트 (이론 + 실행 + 결과)

이 문서는 #11 이후의 실험 네 가지를 **왜 효과가 있을 수 있는지(이론)**, **어떻게 돌리는지(명령)**,
**무엇이 나왔는지(결과)** 순서로 정리한 학습 노트다. 최종 보고서의 "방법·실험" 절에 거의 그대로 옮길 수 있게 썼다.

| 실험 | 기법 | 바꾸는 곳 | GPU | 제출 |
|---|---|---|---|---|
| A | 채점 규칙을 이용한 겹침 변형 (scorer-aware hedging) | 후처리 `--variants` | 없음 | #12 |
| B | 프롬프트 엔지니어링 | `--prompt guide` | 4B 1회 | #13 |
| C | Chain-of-Thought + Self-Consistency | `--prompt cot`, `--temperature`, `vote.py` | 4B 1회 + 5회 | #14, #15 |
| D | 지식 증류 (Knowledge Distillation, LoRA SFT) | `distill_*.py` | 교사 1회 + 학습 | #16 |

---

## 0. 문제를 다시 정식화하기

**입력**: 초록 하나. **출력**: 표현 최대 10개(+ 각 표현의 4지선다 문제).
**점수** = 100 × Recall × Qcheck. Qcheck는 코드로 만든 문제라 항상 1이므로 **Recall만 올리면 된다.**

Recall은 정답(평균 논문당 약 5.3개, 총 5,497개)마다 우리 제출 하나를 **일대일로** 짝지어 계산한다 (`task1/common.py`).

1. 문자열이 같으면(대소문자 무시) 1점 — exact match.
2. 남은 것끼리는 **부분 점수**: 같은 위치에서 겹친 단어의 가중치 합 ÷ 두 표현을 합친 단어의 가중치 합
   (기능어 0.3, 내용어 1.0; 기능어 하나만 겹치면 0점).
3. 부분 점수의 짝은 합이 최대가 되게 고른다 → **헝가리안 알고리즘**(Kuhn, 1955; 할당 문제의 최적해).

이 구조에서 나오는 성질 세 가지가 아래 실험의 출발점이다.

- **Precision은 점수에 없다.** 틀린 제출은 감점이 아니다 → 10자리를 항상 다 채우는 게 이득이다.
- **일대일 매칭이고 겹침을 막지 않는다.** 같은 자리의 표현을 길이를 바꿔 두 번 내도 된다 (실험 A).
- **문제는 "생성"이 아니라 "선택(selection)"이다.** 후보는 규칙 코드가 원문에서 뽑고, 모델은 번호만 고른다.
  그래서 환각(원문에 없는 표현)이 원천적으로 없고, 성능은 ① 후보 범위(coverage)와 ② 고르는 순서(ranking)에 달려 있다.
  지금까지 가장 큰 향상(+4.1, #4→#5)은 ①에서 나왔다. 실험 B·C·D는 ②를, 실험 A는 채점 규칙을 겨냥한다.

> 보고서 포인트: "LLM 하나에 다 맡기기(#1, 10.4점)"에서 "코드가 후보·문제를 만들고 LLM은 고르기만(#5, 50.7점)"으로 바꾼 것이
> 가장 큰 설계 결정이었다. 작은 모델(4B)은 **자유 생성보다 닫힌 선택지에서 고르기**를 훨씬 잘한다.

---

## 실험 A. 겹침 변형 — 채점 규칙을 이용한 위험 분산

### 이론
정답의 **단위(granularity)** 를 모른다. 같은 자리의 정답이 `which`일 수도, `in which`일 수도 있다.

| 우리 제출 | 정답 `which` | 정답 `in which` |
|---|---|---|
| `in which` 하나 | 0.3/0.6 = **0.5** | **1.0** |
| `which` 하나 | **1.0** | 0.5 |
| 둘 다 (자리 2개) | **1.0** | **1.0** |

자리 하나의 **기대 이득(marginal gain)** 으로 생각하면 된다.
k번째 자리의 기대 점수를 g(k)라 하면, 모델이 가치 있다고 본 순서대로 넣으므로 g(k)는 대체로 줄어든다(diminishing returns).
지금 맞는 제출은 약 29%(3,038/10,345)이고, 뒤쪽 자리일수록 낮다.
그러니 **뒤쪽 몇 자리의 g(k)보다 "앞쪽 표현의 다른 길이 변형"의 기대 이득이 크면 바꾸는 게 이득**이다.
이것은 포트폴리오의 위험 분산(hedging)과 같은 논리다: 한 자리에 크게 거는 대신 같은 자리의 여러 해석에 나눠 건다.

이 문제는 일반적으로 **예산 제약 하의 집합 선택**이며, 커버리지형 목적함수는 부분모듈(submodular)이라
"이득이 큰 것부터 하나씩 넣는" 탐욕 알고리즘이 (1−1/e) 근사를 보장한다(Nemhauser et al., 1978).
`merge()`가 우선순위대로 채우는 것이 바로 이 탐욕 선택이다.

### 구현 (`run_agent.py --variants N`)
뒤쪽 N자리를 아래 변형으로 바꾼다 (앞에 고른 표현에서 나온 것부터).
- (가) 앞의 대명사·조동사·관사 떼기: `We show that → show that`, `is able to → able to`
- (나) 전치사+관계사 → 관계사: `in which → which`
- (다) 관계사 → 앞 전치사까지: `which → in which`
- (라) 위치가 겹쳐서 `merge()`가 버렸던 후보 (예: `We show that`과 `show that`)

로컬 확인(규칙 모드, N=3): 문항 10,238 → 10,343개, 10개 미만 논문 81 → 39편, 형식 검사 100%.

### 결과 (#12, 43.6점 — 9번 대비 −7.6) → 가설 기각
| | 정확 일치 | 부분 점수 | 합계 |
|---|---|---|---|
| #9 (변형 없음) | 2,331 | 707 | 2,812.7 |
| #12 (변형 3자리) | 2,016 | 563 | 2,398.0 |

- 변형 2,001개가 뒤쪽 자리의 원래 표현 2,001개를 밀어냈고, 합계가 414.7점 줄었다.
  → **밀려난 뒤쪽 자리 하나의 가치 ≥ 0.21점**, 변형 자리의 가치는 거의 0이었다.
- 해석 ①: 정답 라벨의 단위는 우리 후보 규칙이 만드는 단위(`in which`, `We show that`)와 이미 대체로 같았다.
  같은 자리의 다른 길이 변형은 같은 정답을 두고 경쟁할 뿐이다(일대일 매칭이라 둘 중 하나만 점수를 받는다).
- 해석 ②: "뒤쪽 자리는 잘 안 맞는다"는 전제가 틀렸다. 논문당 정답이 평균 5.3개뿐인데도 8~10번째 자리가 여전히 약 20%씩 맞았다.
  즉 g(k)는 생각보다 천천히 줄어든다 → 자리를 "보험"에 쓰는 것보다 **서로 다른 위치의 새 후보**로 채우는 편이 낫다.
- 교훈(보고서용): 채점 규칙만 보고 세운 기대값 계산이, **정답 분포(라벨 단위)에 대한 잘못된 가정** 때문에 크게 빗나갔다.
  위험 분산은 결과들이 서로 덜 상관될 때만 이득이다 — 같은 위치의 변형은 정답과의 일치가 강하게 상관되어 있었다.
- 조치: `--variants` 기본값 0 유지, 이후 실험에서 쓰지 않는다.

### 생각해 볼 점
- 변형이 정답과 맞을 확률은 **정답 데이터의 단위 분포**에 달려 있다. 결과가 좋으면 "라벨이 짧은 단위를 선호한다"는 간접 증거다.
- N을 키우면 앞쪽 원래 표현을 잃는다 → N=2, 3, 5를 비교하면 g(k) 곡선을 간접적으로 볼 수 있다.

---

## 실험 B. 프롬프트 엔지니어링

### 이론
- **지시의 구체성**: 모델은 "무엇을 피하라"보다 "어떤 성질의 것을 고르라"를 더 잘 따른다.
  #6~#8의 교훈은 "4B 모델은 주제 묘사(형용사+명사, 추상명사+전치사)에 끌린다"였다.
  `guide` 프롬프트는 이 실패 유형을 **일반 원칙**으로 바꿔 넣는다(짧게, 한 단어 기능어도 가치 있음, 다른 분야 논문에 그대로 쓸 수 있는가).
  특정 정답을 넣지 않는 **일반 원칙**이므로 평가셋 누설이 없다.
- **Few-shot의 함정**: #1(few-shot)은 예시 표현을 다른 논문에 그대로 베꼈다.
  예시는 형식뿐 아니라 내용까지 끌어당긴다(anchoring; Brown et al., 2020이 보인 in-context learning의 이면).
  예시의 순서·선택에 따라 성능이 크게 흔들린다는 보고도 있다(Zhao et al., 2021 "Calibrate Before Use"; Lu et al., 2022).
- **제약 디코딩(constrained decoding)**: JSON 스키마를 llama-server가 문법(GBNF)으로 바꿔
  허용되지 않는 토큰의 확률을 0으로 만든다(Willard & Louf, 2023). 출력 형식 오류가 0이 되는 이유다.
- **위치 편향(position bias)**: LLM은 목록 앞쪽 선택지를 더 고르는 경향이 있다(Pezeshkpour & Hruschka, 2024).
  우리 후보 목록은 우선순위 순이라 이 편향이 오히려 "규칙 우선순위"와 같은 방향으로 작용한다.
  → 확장 실험: 후보 순서를 섞어 보여 주면 편향을 측정할 수 있다.

### 결과 (#13, 51.1점 — 9번 대비 −0.1, 사실상 동률)
| | 정확 일치 | 부분 점수 | 합계 |
|---|---|---|---|
| #9 base | 2,331 | 707 | 2,812.7 |
| #13 guide | 2,368 | 650 | 2,809.6 |

- 정확 일치는 37개 늘고 부분 점수는 57점 줄어 합계가 그대로다. "짧게, 한 단어 기능어도 좋다"는 지시가
  선택을 **정답과 딱 맞거나 아예 안 맞는** 짧은 표현 쪽으로 옮겼다 — 점수의 구성은 바뀌었지만 기대값은 같다.
- 해석: 4B 모델의 선택은 프롬프트 문구에 반응은 하지만(구성 변화), 그 변화가 "더 나은 선택"으로 이어지지는 않았다.
  지시 튜닝의 효과가 0.1점 이내라면 잡음 수준이다(적응적 과적합 절 참고).
- 다음(C)은 guide 위에 CoT만 더한 것이므로 #13과 비교한다.

### 실행
```bash
python task1/run_agent.py --split eval --name agent_guide --mode llm --prompt guide --workers 4 \
    --fill-from runs/base_v2/submission_fixed.jsonl   # A(#12)는 손해였으므로 --variants 쓰지 않음
```

---

## 실험 C. Chain-of-Thought + Self-Consistency

### 이론
- **Chain-of-Thought (CoT)**: 답 전에 중간 추론을 쓰게 하면 다단계 문제에서 정확도가 오른다
  (Wei et al., 2022; "Let's think step by step" 한 줄만으로도 효과 — Kojima et al., 2022).
  자기회귀 모델은 앞에 쓴 토큰을 조건으로 다음을 만들므로, **스키마에서 `reasoning`이 `picks`보다 앞에 있어야** 한다.
  (뒤에 있으면 답을 먼저 정하고 이유를 꾸며 내는 것이 된다.)
  우리 과제는 분류에 가까워 CoT 이득이 작을 수 있다 — 이것 자체가 검증할 가설이다.
- **구현에서 겪은 문제 → 두 단계 CoT**: 처음에는 JSON 스키마 안에 `reasoning` 칸을 두었는데, 4B 모델이 "3문장 이내" 지시를
  지키지 못하고 후보를 끝없이 나열해 1,044편 중 1,028편이 출력 한도에서 잘렸다(`finish_reason=length`).
  그래서 Kojima et al.(2022)의 **두 단계 방식**으로 바꿨다: ① 형식 제약 없이 짧게 생각(최대 200토큰, 잘려도 참고용) →
  ② 그 생각을 대화에 남긴 채 번호만 JSON으로. 교훈: **제약 디코딩과 자유 추론을 한 출력에 섞으면 작은 모델은 길이 통제에 실패하기 쉽다.**
- **Self-Consistency (SC)**: 온도를 올려 여러 추론 경로를 뽑고 **답을 다수결로 합친다**(Wang et al., 2023).
  직관: 맞는 답에 이르는 경로는 여러 개지만 틀린 경로는 제각각 다른 곳에 도착한다 → 답의 분포를 주변화(marginalize)하면 잡음이 준다.
  - 앙상블의 분산 감소: 표본의 오류가 서로 덜 상관될수록 평균의 분산이 준다.
  - **Condorcet 배심원 정리**: 각 투표자가 0.5보다 조금이라도 잘 맞히고 독립이면, 다수결 정확도는 투표자 수와 함께 1로 간다.
- **순위 합치기**: 우리 답은 "하나"가 아니라 "순위 목록"이라 다수결 대신 **Borda count**(1등 10점 … 10등 1점)를 쓴다(`vote.py`).
- **언제 효과가 없나**: 표본이 거의 같으면 투표가 아무것도 바꾸지 않는다. `vote.py`가 출력하는 **표본 간 평균 Jaccard**가 1에 가까우면 다양성이 없다는 뜻이다.
  반대로 온도가 너무 높으면 각 표본의 질이 떨어진다 → 질과 다양성의 균형.
- 비용: 표본 수만큼 추론 시간이 늘어난다(5표본 = 5배). 보고서에서 "정확도 대 계산량" 표로 정리하기 좋다.

### CoT 출력 예시 (run `agent_cot`, 1단계 생각, 앞 300자)
전체 1,044편이 오류 없이 끝났다. 13번(guide)과 고른 번호의 일치도는 Jaccard 0.628, 1순위 일치 0.682, 상위 5개 겹침 0.704였다
— 생각을 먼저 쓰게 하는 것만으로 선택의 약 1/3이 바뀌었다.

> **0706.2392** — Some candidates are general academic grammar patterns (e.g., "We show that", "there exists", "leads to") or reusable discourse structures, while others are topic-specific (e.g., "solution of", "relation between", "energy gap parameter"). The most valuable expressions are those that function across d…
>
> **0708.1741** — Some candidates are general academic grammar patterns (e.g., "gives rise to", "fits into", "show that"), reusable across fields. Others are topic-specific (e.g., "properties of the universal $G_{(2)}$ 2-bundle"). The most valuable are those that express general claims, logical connections, or struct…
>
> **0707.0892** — Some candidates are general academic grammar patterns (e.g., relative pronouns, passive constructions, to-infinitive structures), while others are topic-specific (e.g., terms like "Valence Bond Crystal" or "perturbation theory"). The most reusable expressions are those involving common discourse mar…

관찰 (보고서에서 분석할 거리):
1. **지시를 따른 분류**: 세 편 모두 "일반 문법 패턴 vs 주제 특화"로 나누라는 지시대로 생각을 썼다. 모델이 과제의 기준을 말로는 이해하고 있다.
2. **분류 기준의 흔들림**: `solution of`, `relation between`(명사+전치사)을 주제 특화로 분류했다. 우리 규칙은 이것을 일반 패턴(단어+전치사)으로 본다.
   → CoT가 "명사가 들어가면 주제 특화"라는 **표면적 휴리스틱**으로 흐를 수 있다. 이것이 점수에 이득인지 손해인지는 제출 결과로 판단한다.
3. **후보 밖 언급(근거 이탈)**: "energy gap parameter", "Valence Bond Crystal", "properties of the universal … 2-bundle"은 후보 목록에 없는 초록 속 표현이다.
   생각이 후보 목록이 아니라 초록 전체를 보고 있다는 뜻이다. 2단계에서 번호만 고르므로 결과에는 섞이지 않지만,
   **추론이 실제 선택지에 근거(grounding)하지 않을 수 있다**는 CoT의 알려진 약점을 보여 준다 (추론이 답의 실제 이유가 아닐 수 있음 — faithfulness 문제; Turpin et al., 2023).
4. **틀에 박힌 문장**: 세 편 모두 "Some candidates are general academic grammar patterns (e.g., …)"로 시작한다.
   온도 0에서는 생각의 형식이 거의 고정된다 → Self-Consistency에서 온도를 올려야 다양한 경로가 나온다는 근거.

### 결과 (#14, 51.4점 — 9번 대비 +0.2, 13번 대비 +0.3, 새 최고)
| | 정확 일치 | 부분 점수 | 합계 |
|---|---|---|---|
| #9 base | 2,331 | 707 | 2,812.7 |
| #13 guide | 2,368 | 650 | 2,809.6 |
| #14 cot | 2,386 | 646 | 2,822.9 |

- guide와 같은 문구에 "먼저 생각"만 더했는데 선택의 약 1/3이 바뀌었고(Jaccard 0.628), 정확 일치가 18개 더 늘었다.
- 다만 +0.2~0.3점은 표본 하나의 차이로는 잡음과 구별하기 어렵다. "CoT가 해를 끼치지 않고 약간 낫다" 정도로 서술하는 것이 정직하다.
- 선택 과제처럼 추론 단계가 적은 문제에서는 CoT 이득이 작다는 기존 관찰(Wei et al., 2022 — 효과는 다단계 추론 과제와 큰 모델에서 크다)과 맞다.

### 실행
```bash
# C-1: CoT 한 번 (온도 0)
python task1/run_agent.py --split eval --name agent_cot --mode llm --prompt cot --workers 4 \
    --fill-from runs/base_v2/submission_fixed.jsonl
# C-2: self-consistency 표본 5개 (온도 0.7, seed 1~5)
for s in 1 2 3 4 5; do
  python task1/run_agent.py --split eval --name sc_$s --mode llm --prompt cot --temperature 0.7 --seed $s --workers 4
done
python task1/vote.py runs/sc_1 runs/sc_2 runs/sc_3 runs/sc_4 runs/sc_5 --out agent_sc5
python task1/run_agent.py --split eval --name agent_sc5 --mode llm \
    --fill-from runs/base_v2/submission_fixed.jsonl   # "이번에 실행 0편"
```
### 결과 (#15, 52.1점 — 14번 대비 +0.7, 새 최고)
| | 정확 일치 | 부분 점수 | 합계 |
|---|---|---|---|
| #14 cot (온도 0, 1회) | 2,386 | 646 | 2,822.9 |
| #15 SC 5표본 투표 | 2,425 | 652 | 2,866.2 |

- 지금까지 "고르기" 쪽 개선 중 가장 큰 향상(+43점, +0.7)이다. 정확 일치가 39개 늘었다.
- 표본 간 평균 Jaccard 0.700 — 온도 0.7에서 표본이 충분히 달랐다(투표가 의미를 가질 다양성).
  투표 결과는 14번(온도 0 한 번)과 Jaccard 0.735로, 선택의 약 1/4이 바뀌었다.
- 해석: 단일 표본(온도 0)의 선택에는 **우연한 요소**가 섞여 있고, 여러 경로의 "합의"가 그 잡음을 줄였다
  → Wang et al.(2023)의 주장과 배심원 정리의 직관이 선택 과제에서도 성립했다.
- 비용: 추론 호출 10배(표본 5개 × 두 단계). 정확도 대 계산량의 교환이 분명한 사례 — 보고서의 "비용" 표에 넣는다.
- **#16 (10표본) = 52.4점 (+0.3)**: 5→10표본으로 선택은 약 8%만 바뀌었고(Jaccard 0.924) 점수는 +0.3.
  표본 수에 따른 이득이 **줄어드는(체감) 모양**이다: 1표본(51.4) → 5표본(52.1, +0.7) → 10표본(52.4, +0.3).
  투표 결과가 표본 분포의 "최빈 순위"로 수렴하기 때문이다 — 더 늘려도 이득은 점점 작아질 것으로 예상된다.
- 남은 질문: 표본 수를 3, 5, 10으로 바꾸면 이득이 어떻게 포화되는가? (제출 여유가 있으면 확장 실험)

CoT가 이득이 없으면(C-1 ≤ B) SC 표본을 `--prompt guide`로 뽑아도 된다 (CoT 없는 SC = 표본 앙상블).

---

## 실험 D. 지식 증류 (Knowledge Distillation)

### 이론
- **기본 아이디어**(Hinton et al., 2015): 큰 교사 모델의 출력을 작은 학생 모델이 따라 하도록 학습한다.
  원래 논문은 교사의 **부드러운 확률(soft targets, 온도 T)** 을 맞추게 한다. 오답에 준 작은 확률에도 "어떤 선택지끼리 비슷한가"라는 정보(dark knowledge)가 들어 있다.
- **시퀀스 수준 증류**(Kim & Rush, 2016): 생성 모델에서는 교사가 만든 **출력 문장 자체**를 정답처럼 써서 SFT한다.
  우리는 이 방식이다 (교사가 고른 번호 목록 JSON을 학생이 그대로 내도록 학습).
- **근거까지 증류**(Hsieh et al., 2023 "Distilling Step-by-Step"): 교사의 추론(rationale)도 함께 배우게 하면 적은 데이터로 더 잘 배운다 → `--with-reasoning` 옵션.
- **LoRA**(Hu et al., 2022): 가중치 W를 고정하고 ΔW = B·A (rank r ≪ d)만 학습한다.
  4B 전체가 아니라 수천만 개 파라미터만 학습하므로 24GB GPU 하나로 가능하고, 합치면(merge) 추론 비용이 늘지 않는다.
  **합친 모델의 파라미터 수는 원래와 같다(4.0B)** → 규칙(4B 이하) 안.
- **라벨을 쓰지 않는다**: 교사는 초록과 후보 목록만 보고 고른다. 정답 라벨은 어디에도 들어가지 않는다.
  다만 학습 입력이 평가셋 초록이므로 **전이적(transductive) 학습**이다 — 보고서에 이 점을 밝힌다.
- **한계와 측정**
  - 학생은 대체로 교사를 넘지 못한다 → 교사가 4B보다 잘 고를 때만 의미가 있다.
  - 교사(12B) 결과는 규칙상 제출하지 않으므로 교사의 점수는 직접 모른다. 대신
    ① 학생-교사 **일치도**(Jaccard, 1순위 일치; `compare_picks.py`, 검증용 10% 논문)가 학습 전보다 올랐는지,
    ② 학생 제출 점수가 오르는지 두 가지로 판단한다.
  - 학습 후 Q8_0 양자화를 다시 하므로 아주 작은 차이가 생길 수 있다.

> **⚠ 보류 (2026-12-04)**: 평가셋 초록으로 학습하면 학생은 90% 논문에서 교사의 답을 **외워서** 다시 낸다.
> 자기 증류는 일반화가 아니라 암기가 되고, 12B 교사라면 사실상 12B의 결과를 4B 이름으로 내는 것이 되어 "추론 모델 4B 이하" 규칙의 취지에 어긋날 수 있다.
> 제대로 하려면 **평가셋이 아닌 다른 arXiv 초록**으로 학습하고 평가셋은 시험에만 써야 한다. 점수 이득도 불확실해 진행하지 않고, SC 표본 확대(5→10)를 먼저 했다.

### 교사 선택: 큰 모델 vs 자기 자신의 투표 결과 (#15 이후 추가)
- 원래 계획은 Gemma 12B를 교사로 쓰는 것이었다. 하지만 12B의 선택 품질은 제출로 확인할 수 없다(규칙상 제출하지 않음).
- #15에서 **4B 자신의 SC 투표 결과가 52.1점**으로 측정되었다. 이것을 교사로 쓰면
  ① 교사 품질을 이미 알고 있고, ② 학생과 교사가 같은 크기라 규칙 문제가 전혀 없고,
  ③ 학생은 추론 때 호출 1번(온도 0)으로 투표 결과를 흉내 낸다 → **계산량 10배를 학습으로 상각(amortize)**한다.
- 이론: **Large Language Models Can Self-Improve**(Huang et al., 2022) — CoT + self-consistency로 얻은
  다수결 답을 정답처럼 써서 같은 모델을 미세조정하면, 라벨 없이 성능이 오른다. 앙상블을 단일 모델로 증류하는
  Hinton et al.(2015)의 원래 동기(앙상블은 비싸니 하나의 모델에 압축)와도 같다.
- 기대: 학생(1회 추론)이 52.1에 가까워지면 성공(비용 1/10). 52.1을 넘기는 쉽지 않다 — 학생은 교사를 흉내 내기 때문.
  학생 + SC를 다시 하면 더 오를 수도 있다(반복 자기 개선).

권장 순서: **D-a 자기 증류(교사 = runs/agent_sc5)** 를 먼저 하고, 여유가 있으면 D-b(교사 = Gemma 12B)를 비교한다.

```bash
# D-a 자기 증류: 교사 = SC 투표 결과
python task1/distill_data.py --teacher runs/agent_sc5 --out data/distill_self
python task1/compare_picks.py runs/agent_sc5 runs/agent_llm5 --ids data/distill_self/val_ids.txt   # 학습 전(원래 4B, base) 일치도
# (학습·변환·서빙은 아래 D-2~D-3과 같고 --data data/distill_self --out runs/distill_self 로 바꾼다)
python task1/run_agent.py --split eval --name agent_student_self --mode llm --prompt base --workers 4     --fill-from runs/base_v2/submission_fixed.jsonl
python task1/compare_picks.py runs/agent_sc5 runs/agent_student_self --ids data/distill_self/val_ids.txt  # 학습 후 일치도
```

### 실행 (클러스터)
```bash
# D-1 교사: CleverFlow의 Gemma 4 12B 서버(:1234, -np 2)로 고르기 (라벨 없음). 결과는 제출하지 않는다.
python task1/run_agent.py --split eval --name teacher_cot --mode llm --prompt cot \
    --base-url http://127.0.0.1:1234/v1 --model gemma-4-12b --workers 2
# 학습 전 일치도 (원래 4B vs 교사)
python task1/distill_data.py --teacher runs/teacher_cot            # data/distill/train·val
python task1/compare_picks.py runs/teacher_cot runs/agent_llm5 --ids data/distill/val_ids.txt

# D-2 학생 학습 (p3server :1235 를 먼저 끈다 — GPU 메모리)
pip install -U transformers peft accelerate
huggingface-cli download Qwen/Qwen3-4B-Instruct-2507 --local-dir /home/work/paperlingo/models/Qwen3-4B-Instruct-2507
python task1/distill_train.py --model /home/work/paperlingo/models/Qwen3-4B-Instruct-2507 \
    --data data/distill --out runs/distill_lora --epochs 2 --merge

# D-3 GGUF 변환 → 학생 서버
# (주의: requirements-convert_hf_to_gguf.txt 를 설치하면 CPU용 torch로 바뀔 수 있어 설치하지 않는다.
#  클러스터 NGC 이미지에서는 transformers==4.57.1 + peft==0.17.1 조합을 썼다 — peft 0.22는 깨진 Transformer Engine 때문에 import 실패)
python /home/work/cfagent/llama.cpp/convert_hf_to_gguf.py runs/distill_lora/merged --outtype q8_0 \
    --outfile /home/work/paperlingo/models/Qwen3-4B-distill-Q8_0.gguf
/home/work/cfagent/llama.cpp/build/bin/llama-server -m /home/work/paperlingo/models/Qwen3-4B-distill-Q8_0.gguf \
    -c 32768 -np 4 -ngl 99 --jinja --host 127.0.0.1 --port 1235

# D-4 학생으로 고르기 + 일치도 + 제출 파일
python task1/run_agent.py --split eval --name agent_student --mode llm --prompt base --workers 4 \
    --fill-from runs/base_v2/submission_fixed.jsonl
python task1/compare_picks.py runs/teacher_cot runs/agent_student --ids data/distill/val_ids.txt
```

### D-수정. 외부 초록으로 하는 자기 증류 (실제로 진행하는 방법)
**설계**: 학습 입력 = 평가셋과 겹치지 않는 arXiv 초록(`task1/fetch_arxiv.py`, 평가셋의 147개 분야에서 같은 수씩, 평가·예시 논문 ID 제외).
교사 = 4B 자신의 SC(cot, 온도 0.7, 5표본, Borda) — 평가셋에서 52.1점으로 품질이 확인된 방식.
학생 = Qwen3-4B-Instruct-2507 + LoRA, **base 프롬프트·온도 0·호출 1번**. 평가셋은 시험에만 쓴다.

**무엇을 묻는 실험인가**: "10번 호출하는 투표의 판단을, 처음 보는 논문에서 1번 호출로 재현할 수 있는가?"
(Huang et al., 2022의 자기 개선 + Hinton et al., 2015의 앙상블 압축). 라벨은 어디에도 쓰지 않는다.

**측정**
1. 외부 초록 검증용 10%에서 학생-교사 일치도: 학습 전(원래 4B, base) → 학습 후. 오르면 "판단을 배웠다".
2. 평가셋 제출 점수: 학습 전 base(#9, 51.2) · 교사 방식(#15, 52.1) 사이 어디에 오는가.

```bash
# D-1 교사: 외부 초록에 SC 5표본 → 투표
for s in 1 2 3 4 5; do python task1/run_agent.py --papers data/external_papers.jsonl --name ext_sc_$s --mode llm     --prompt cot --temperature 0.7 --seed $s --workers 4 | grep "/"; done
python task1/vote.py runs/ext_sc_1 runs/ext_sc_2 runs/ext_sc_3 runs/ext_sc_4 runs/ext_sc_5 --out ext_sc5
# D-2 학습 데이터 + 학습 전 일치도 (원래 4B, base, 온도 0)
python task1/distill_data.py --teacher runs/ext_sc5 --papers data/external_papers.jsonl --out data/distill_ext
python task1/run_agent.py --papers data/external_papers.jsonl --name ext_base --mode llm --prompt base --workers 4
python task1/compare_picks.py runs/ext_sc5 runs/ext_base --ids data/distill_ext/val_ids.txt
# D-3 학습 (p3server 끄고), 변환, 학생 서버 — 위 D-2·D-3 명령에서 --data data/distill_ext --out runs/distill_ext
# D-4 학습 후 일치도 + 평가셋 제출 파일
python task1/run_agent.py --papers data/external_papers.jsonl --name ext_student --mode llm --prompt base --workers 4
python task1/compare_picks.py runs/ext_sc5 runs/ext_student --ids data/distill_ext/val_ids.txt
python task1/run_agent.py --split eval --name agent_student --mode llm --prompt base --workers 4     --fill-from runs/base_v2/submission_fixed.jsonl
```

**D-1·D-2 결과 (2026-12-04)**

| 항목 | 값 |
|---|---|
| 교사 실행 오류 (seed 1~5) | 6 · 2 · 0 · 0 · 0편 → 8편은 4표본으로 투표 |
| 외부 초록 SC5 표본끼리 평균 Jaccard | **0.718** (평가셋 SC5는 0.700 → 외부 초록에서도 교사가 같은 정도로 흔들린다) |
| 학습 데이터 | train 1,591편 · val 201편 · 건너뜀 0 · 평가셋 겹침 0 |
| **학습 전** 학생(원래 4B, base, 온도 0) vs 교사, val 201편 | Jaccard **0.669** · 1순위 일치 **0.517** · 상위 5개 겹침 **0.647** |

해석: 원래 4B의 한 번 호출은 이미 교사와 2/3쯤 겹친다 (같은 모델이니 당연). 증류가 배울 수 있는 몫은
나머지 1/3 — 투표가 한 번 호출과 다르게 고르는 부분이다. 학습 후 Jaccard가 0.669보다 확실히 올라야
(예: 0.75 이상) "투표의 판단을 한 번 호출로 옮겼다"고 말할 수 있다. 1순위 일치(0.517)는 순서까지 보는 더 엄격한 지표다.

**D-3·D-4 결과 (2026-12-04)**: LoRA r16, 2 epoch, 398 스텝(A5000, 스텝당 약 3.9초 ≈ 26분), train loss 1.89(10스텝) → 0.44(20) → 0.36(30) …, val loss는 로그 `runs/distill_ext_train.log` 참고

| val 201편, 교사(ext_sc5)와 비교 | Jaccard | 1순위 일치 | 상위 5개 겹침 |
|---|---|---|---|
| 학습 전 (원래 4B, base, 호출 1번) | 0.669 | 0.517 | 0.647 |
| **학습 후 (학생, base, 호출 1번)** | **0.843** | **0.766** | **0.807** |
| 참고: 교사 표본 하나끼리 | 0.718 | – | – |

해석: 학생은 처음 보는 논문(학습에 쓰지 않은 val)에서 **교사 표본 하나보다 투표 결과와 더 닮았다**
(0.843 > 0.718). 즉 표본 하나의 흔들림이 아니라 투표의 "합의"를 배웠다 — 앙상블 압축(Hinton 2015)이
처음 보는 입력에서 일어났다는 증거다. 다만 교사를 100% 따라 하지는 못했다(남은 16%).
일치도는 정답 라벨 없이 잰 것이므로, 실제 점수는 평가셋 제출(#17)로만 확인한다.
예상: 51.4(#14, 호출 2번) ~ 52.1(#15 = 교사 방식) 사이.

---

## 실험 프로토콜과 연구 윤리

- **한 번에 하나만 바꾼다** (ablation). 각 제출은 직전 최고 설정에서 한 요소만 바꾼다. 기록은 `submissions.csv`.
- **비교는 전체 점수로만** 한다. 사이트 결과 화면의 항목별 일치 표시나 참조 텍스트를 규칙·학습 데이터에 넣지 않는다(평가 라벨 누설).
- **적응적 과적합 주의**: 같은 평가셋에 제출을 많이 할수록, 고른 "최고 설정"이 평가셋 우연에 맞춰질 수 있다
  (adaptive data analysis; Dwork et al., 2015 "The reusable holdout"). 차이가 0.1~0.3점이면 잡음일 수 있다는 점을 보고서에 적는다.
  — 예: #10(51.1) vs #9(51.2)는 같다고 보는 게 맞다.
- **규칙 준수**: 추론 모델은 Qwen3-4B(공식 4.0B) 하나, 교사 결과는 제출하지 않음, 학생은 LoRA 병합 후에도 4.0B.

---

## 결과 (제출 후 채운다)

| 번호 | run | 바꾼 것 | 점수 | 직전 최고 대비 | 비고 |
|---|---|---|---|---|---|
| 9 | agent_llm5 | (기준) role/exist/perfect/phrasal | 51.2 | — | 최고 |
| 11 | agent_llm7 | #9 + 빈칸 채우기 전용 후보 | | | |
| 12 | agent_v12 | + 겹침 변형 3자리 | **43.6** | **−7.6** | 가설 기각. 변형 2,001개가 뒤쪽 자리를 밀어냄 |
| 13 | agent_guide | 프롬프트 guide | **51.1** | −0.1 (동률) | 정확 +37, 부분 −57 |
| 14 | agent_cot | 프롬프트 cot (두 단계, 온도 0) | **51.4** | +0.2 (최고) | 정확 2,386 + 부분 646; guide 대비 Jaccard 0.628 |
| 15 | agent_sc5 | SC 5표본 Borda (cot, 온도 0.7) | **52.1** | **+0.7 (최고)** | 정확 2,425 + 부분 652; 표본 간 Jaccard 0.700, 14번 대비 0.735 |
| 16 | agent_sc10 | SC 10표본 Borda (cot, 온도 0.7) | **52.4** | **+0.3 (최고)** | 정확 2,442 + 부분 645; 15번 대비 Jaccard 0.924 |
| 17 | agent_student | 외부 초록 자기 증류 학생 (base, 온도 0, 1회 호출) | **52.3** | −0.1 (동률) | 정확 **2,453 (역대 최다)** + 부분 623; 외부 val 교사 일치도 Jaccard 0.669 → 0.843 |

**호출 수 대비 점수 (추론 비용)**: 한 논문에 모델을 몇 번 부르는가.

| 방식 | 호출 수/논문 | 점수 |
|---|---|---|
| base (#9) | 1 | 51.2 |
| cot (#14) | 2 | 51.4 |
| SC5 (#15, 교사 방식) | 10 | 52.1 |
| SC10 (#16) | 20 | 52.4 |
| **증류 학생 (#17)** | **1** | **52.3** |

해석: 학생은 호출 1번으로 자기 교사(SC5, 10번 호출, 52.1)를 넘었고 SC10(20번 호출)과 사실상 같다(차이 0.1 = 잡음 범위).
교사보다 학생이 높은 것은 이상하지 않다 — 학생은 1,591편에서 투표의 일관된 경향만 배우고
표본별 잡음은 평균되어 사라지기 때문이다(Furlanello 2018 "Born-Again Networks"도 같은 현상을 보고).
정확 일치가 늘고(+28 vs #15) 부분 점수가 준 것(−29)은 학생이 더 짧고 확실한 표현을 고르는 쪽으로 기울었다는 뜻이다.
정답 라벨은 학습·선택 어디에도 쓰지 않았고, 평가셋 초록도 학습에 쓰지 않았다.

## 보고서에서 다룰 질문

1. 겹침 변형이 이득이었다면, 그것은 모델의 능력인가 채점 규칙의 성질인가? (벤치마크 설계 관점의 피드백)
2. CoT가 "선택" 과제에서도 도움이 되었나? 안 되었다면 왜? (추론 단계가 적은 과제)
3. SC의 이득은 표본 다양성(Jaccard)과 어떤 관계였나? 비용 대비 이득은?
4. 증류: 일치도(0.669→0.843)와 점수(52.3)가 함께 올랐다. 호출 20번짜리 앙상블을 1번 호출로 압축한 것 — 비용 1/20로 같은 성능.
5. 가장 큰 향상은 어디서 왔나: 후보 범위(규칙) vs 고르기(모델) vs 채점 규칙 이용.

## 참고문헌

- Brown, T. et al. (2020). Language Models are Few-Shot Learners. *NeurIPS*.
- Dwork, C. et al. (2015). The reusable holdout: Preserving validity in adaptive data analysis. *Science* 349(6248).
- Furlanello, T., Lipton, Z., Tschannen, M., Itti, L., & Anandkumar, A. (2018). Born-Again Neural Networks. *ICML*.
- Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the Knowledge in a Neural Network. *arXiv:1503.02531*.
- Hsieh, C.-Y. et al. (2023). Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes. *Findings of ACL*.
- Hu, E. et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR*.
- Huang, J. et al. (2022). Large Language Models Can Self-Improve. *arXiv:2210.11610* (EMNLP 2023).
- Kim, Y., & Rush, A. (2016). Sequence-Level Knowledge Distillation. *EMNLP*.
- Kojima, T. et al. (2022). Large Language Models are Zero-Shot Reasoners. *NeurIPS*.
- Kuhn, H. W. (1955). The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly*.
- Lu, Y. et al. (2022). Fantastically Ordered Prompts and Where to Find Them. *ACL*.
- Nemhauser, G., Wolsey, L., & Fisher, M. (1978). An analysis of approximations for maximizing submodular set functions. *Mathematical Programming*.
- Pezeshkpour, P., & Hruschka, E. (2024). Large Language Models Sensitivity to The Order of Options in Multiple-Choice Questions. *Findings of NAACL*.
- Turpin, M. et al. (2023). Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting. *NeurIPS*.
- Wang, X. et al. (2023). Self-Consistency Improves Chain of Thought Reasoning in Language Models. *ICLR*.
- Wei, J. et al. (2022). Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. *NeurIPS*.
- Willard, B., & Louf, R. (2023). Efficient Guided Generation for Large Language Models. *arXiv:2307.09702*.
- Zhao, Z. et al. (2021). Calibrate Before Use: Improving Few-Shot Performance of Language Models. *ICML*.

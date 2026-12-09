# Task 1 · 기준선 (트랙 A)

논문마다 4B 모델을 **한 번만** 불러 표현과 문제를 함께 생성하고, 출력을 고치지 않고 그대로 제출 파일로 만든다.
트랙 B(코드 후보 + 4B 선정 + 코드 문제)와 비교하는 출발점이다. 전체 설계는 `../DESIGN.md`, 흐름은 `../agent_dag.png`.

| 파일 | 역할 |
|---|---|
| `common.py` | 데이터 읽기, 초록에서 표현 찾기, 부분 점수 (`python task1/common.py` = 사이트 예시 5개 재현 확인) |
| `prompts.py` | 기준선 프롬프트와 JSON 스키마 |
| `llm.py` | OpenAI 호환 서버 클라이언트 (표준 라이브러리만) |
| `run_baseline.py` | 실행. 일부만 실행, 이어서 실행, 동시 요청. 기본 서버 `127.0.0.1:1235`, temperature 0 |
| `validate.py` | 제출 전 구조·코드 검사 (Qcheck 4항목) |
| `score_task1.py` | 예시 2편 로컬 채점 (Recall) |

## 0. 모델 받기 (클러스터, 한 번만)

공지 4: 추론 모델은 BF16 기준 4B 이하. Qwen3-4B-Instruct-2507(4.0B)을 쓴다.

```bash
cd /home/work/paperlingo && mkdir -p models
pip install -q -U "huggingface_hub[cli]"
# 파일 이름은 저장소 페이지에서 확인 (Q8_0 권장: 품질 거의 그대로, 약 4.3GB)
huggingface-cli download unsloth/Qwen3-4B-Instruct-2507-GGUF Qwen3-4B-Instruct-2507-Q8_0.gguf --local-dir models
```

## 1. Phase 3 전용 서버 (tmux 창 하나)

CleverFlow 서버(:1234)와 따로 띄운다. 4B Q8_0은 약 5GB라 A5000에 같이 올라간다.

```bash
/home/work/cfagent/llama.cpp/build/bin/llama-server \
  -m /home/work/paperlingo/models/Qwen3-4B-Instruct-2507-Q8_0.gguf \
  -c 32768 -np 4 -ngl 99 --jinja --host 127.0.0.1 --port 1235
nvidia-smi   # 두 서버 합쳐 메모리가 넉넉한지 확인
```

## 2. 실행

```bash
cd /home/work/paperlingo/phase3
curl -s http://127.0.0.1:1235/v1/models | head -c 300

# 예시 2편 → 로컬 채점 (0911.3369는 프롬프트 예시라 부풀려짐 → 1109.3182를 본다)
python task1/run_baseline.py --split example --name base_ex
python task1/score_task1.py runs/base_ex/submission.jsonl --detail

# 평가셋 50편 (seed 42로 항상 같은 50편)
python task1/run_baseline.py --split eval --limit 50 --name base_50 --workers 4
python task1/validate.py runs/base_50/submission.jsonl --split eval --show 20

# 평가셋 전체 → 사이트 제출용 (끊기면 같은 명령으로 이어서)
python task1/run_baseline.py --split eval --name base_full --workers 4 --pad-all
```

- `--workers`는 llama-server의 `-np` 이하로 둔다.
- 결과는 `runs/<name>/`: `raw.jsonl`(LLM 원문), `submission.jsonl`, `config.json`.
- 제출은 총 200회 → 50편 결과는 사이트에 내지 않는다. 사이트에는 1,044편 전체만, 단계가 바뀔 때만 낸다.
- 재현성: temperature 0이라도 `-np`(동시 처리) 값에 따라 결과가 아주 조금 달라질 수 있다. 최종 버전은 `-np`와 `--workers`까지 기록해 같은 설정으로 다시 돌린다.
- 서버 없이 흐름만 확인: `--fake`.

# 트랙 B · 코드 후보 + (선택) 4B 선택 + 코드 문제

| 파일 | 역할 |
|---|---|
| `candidates.py` | 초록에서 문법 패턴 후보를 규칙으로 뽑는다 (관계사, 단어+전치사, 고정 구, 주장 틀, to부정사, 비교, 분사구문, 연결어, 수동·조동사). `python task1/candidates.py --split eval` = 통계 |
| `questions.py` | 표현 하나로 4지선다를 코드로 만든다 (전치사→다른 전치사, 관계사→다른 관계사, 동사→다른 어형). 코드 검사 항상 통과 |
| `run_agent.py` | `--mode rules`(LLM 없음) 또는 `--mode llm`(4B가 후보 번호만 고름). `--fill-from`으로 후보가 모자란 논문을 이전 실행 표현으로 채움 |

```bash
# GPU 없이 (PC에서도 됨)
python task1/run_agent.py --split eval --name agent_rules_fill --mode rules --fill-from runs/base_v2/submission_fixed.jsonl
# 4B 선택 (p3server :1235 필요)
python task1/run_agent.py --split eval --name agent_llm --mode llm --workers 4 --fill-from runs/base_v2/submission_fixed.jsonl
python task1/validate.py runs/agent_llm/submission.jsonl --split eval
```

# PaperLingo Task 1 · 체크포인트 실행 방법

초록 1,044편(`paperlingo-evaluation-papers.jsonl`)에서 논문마다 표현을 최대 10개 고르고 4지선다 빈칸 문제를 만들어
제출 파일(`runs/<이름>/submission.jsonl`)을 만든다. 추론 모델은 **Qwen3-4B-Instruct-2507 (공식 4.0B)** 하나뿐이다.

| 버전 | 제출 | 점수 | 모델 | 논문당 호출 | 실행 |
|---|---|---|---|---|---|
| **A. 자기 일관성 10표본** | #16 | **52.4** (최고) | 공개 Qwen3-4B-Instruct-2507 Q8_0 | 20 | `bash scripts/run_sc10.sh` |
| B. 증류 학생 | #17 | 52.3 | Qwen3-4B + 이 폴더의 LoRA 병합 (4.0B) Q8_0 | 1 | `bash scripts/run_student.sh` |

두 버전 모두 같은 코드 파이프라인을 쓴다:
**① 코드가 초록에서 문법 패턴 후보를 만든다 → ② 4B 모델이 후보 번호로 최대 10개를 고른다 → ③ 코드가 빈칸 문제와 오답을 만들고 검사한다.**
모델은 원문에 있는 후보 중에서만 고르므로 원문에 없는 표현이 나올 수 없고, 문제는 코드가 만들어 형식 검사(Qcheck)를 100% 통과한다.

---

## 0. 준비물

- Linux, NVIDIA GPU (확인 환경: RTX A5000 24GB, CUDA 12.8). 버전 A는 GPU 메모리 약 9GB, 버전 B 모델 만들기는 약 10GB.
- Python 3.10 이상. **파이프라인 코드는 표준 라이브러리만** 쓴다 (서버는 llama.cpp).
- 버전 B 모델을 만들 때만: `pip install torch "transformers==4.57.1" "peft==0.17.1" accelerate huggingface_hub`
  (peft 0.22 + transformers 5.x 조합은 NVIDIA NGC 이미지에서 Transformer Engine 때문에 import가 실패했다)
- 실제 버전 기록은 `ENVIRONMENT.txt`.
- NFS 스토리지 주의: 확인 환경에서는 `cp`가 서버 쪽 복사(`handle_async_copy`)에서 멈췄다. 큰 파일은 `cat 원본 > 대상`으로 옮기고,
  체크포인트는 로컬 디스크에서 묶었다 (`OUT=/tmp/ckpt bash scripts/make_checkpoint.sh`).

## 1. llama.cpp 빌드 (한 번만)

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout <ENVIRONMENT.txt의 commit>      # 같은 버전으로 맞출 때
cmake -B build -DGGML_CUDA=ON && cmake --build build --config Release -j
pip install gguf sentencepiece                # 버전 B의 GGUF 변환용 (requirements 파일 전체 설치는 torch를 바꿀 수 있어 하지 않는다)
```

## 2. 버전 A 실행 (52.4점)

```bash
# 공개 모델 받기 (약 4.3GB). sha256은 ENVIRONMENT.txt와 비교
python -c "from huggingface_hub import hf_hub_download as d; print(d('unsloth/Qwen3-4B-Instruct-2507-GGUF', 'Qwen3-4B-Instruct-2507-Q8_0.gguf', local_dir='models'))"

# 서버 (다른 터미널/tmux 창)
llama.cpp/build/bin/llama-server -m models/Qwen3-4B-Instruct-2507-Q8_0.gguf \
    -c 32768 -np 4 -ngl 99 --jinja --host 127.0.0.1 --port 1235

# 실행 (이 폴더에서): seed 1~10 표본 → Borda 투표 → 제출 파일 → 검사
bash scripts/run_sc10.sh
```
결과: `runs/sc10/submission.jsonl`. 표본마다 로그는 `logs/sc10_<seed>.log`.

## 3. 버전 B 실행 (52.3점)

```bash
# 공개 원본 모델(HF 형식, 약 8GB) 받기
python -c "from huggingface_hub import snapshot_download as d; print(d('Qwen/Qwen3-4B-Instruct-2507', local_dir='models/Qwen3-4B-Instruct-2507'))"

# 원본 + weights/student_lora 병합 → Q8_0 GGUF
BASE=models/Qwen3-4B-Instruct-2507 LLAMA=llama.cpp OUT=models/student bash scripts/build_student_model.sh

# 서버 (버전 A 서버를 끄고 같은 포트로)
llama.cpp/build/bin/llama-server -m models/student/Qwen3-4B-PaperLingo-student-Q8_0.gguf \
    -c 32768 -np 4 -ngl 99 --jinja --host 127.0.0.1 --port 1235

bash scripts/run_student.sh
```
결과: `runs/student/submission.jsonl`.

## 4. 제출한 결과와 비교 (재현 확인)

```bash
python task1/compare_picks.py runs/sc10 reference/sc10_picks.jsonl         # 버전 A
python task1/compare_picks.py runs/student reference/student_picks.jsonl   # 버전 B
```
`reference/`에는 실제로 사이트에 제출한 실행의 고른 번호(`*_picks.jsonl`)와 제출 파일(`*_submission.jsonl`)이 있다.
llama-server는 여러 요청을 동시에 처리(-np 4)하므로 온도 0에서도 GPU 연산 순서에 따라 아주 일부 선택이 달라질 수 있다.
재현 시험에서 측정한 일치도는 아래 표에 적는다.

| 재현 시험 (깨끗한 폴더) | 제출 실행과 Jaccard | 1순위 일치 | 걸린 시간 |
|---|---|---|---|
| 버전 A | (기입) | (기입) | (기입) |
| 버전 B (2026-12-04, 어댑터로 모델을 새로 만들어 실행) | **0.979** | **0.976** | 실행 3분 (검사 100%, 오류 0) |

---

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `task1/` | 파이프라인 코드. `candidates.py` 후보, `run_agent.py` 고르기·병합, `questions.py` 문제, `validate.py` 검사, `vote.py` 투표, `distill_*.py`·`merge_lora.py` 증류 |
| `scripts/` | 실행 스크립트 (위 2~3단계, `train_student.sh` 재학습, `make_checkpoint.sh` 이 폴더 만들기) |
| `inputs/fill_base_v2.jsonl` | 후보가 10개보다 적은 논문의 빈자리 채우기용 (제출 #2의 같은 4B 모델 결과 + 후처리). 두 버전 공통 |
| `weights/student_lora/` | 버전 B의 LoRA 어댑터 (r=16, alpha=32, 7개 projection 층, 학습 파라미터 33M = 0.81%) |
| `training/` | 학생 학습 자료: 교사(4B 자기 일관성 5표본) 투표 결과, 학습 1,591편/검증 201편 데이터, 학습 로그 |
| `data/external_papers.jsonl` | 학습에 쓴 외부 arXiv 초록 1,792편 (평가셋·예시 논문 ID 제외, 정답 라벨 없음) |
| `reference/` | 실제 제출 실행의 고른 번호와 제출 파일 |
| `docs/` | 실험 노트(`EXPERIMENTS.md`, 이론과 17회 제출 분석), 진행 보고서(`PROGRESS_REPORT.md`) |
| `submissions.csv` | 제출 기록 전체 |
| `SHA256SUMS` | 파일 무결성 확인: `sha256sum -c SHA256SUMS` |

## 규칙 확인

- 추론 모델: Qwen3-4B-Instruct-2507, 공식 4.0B. 버전 B는 LoRA를 병합해도 파라미터 수가 같다 (`merge_lora.py`가 출력).
- 더 큰 모델이나 상용 LLM은 어디에도 쓰지 않았다. 버전 B의 교사도 같은 4B 모델이다 (자기 증류).
- 평가셋 정답이나 사이트의 항목별 일치 정보는 규칙·학습 데이터에 쓰지 않았다. 평가셋 초록은 학습에 쓰지 않았다.

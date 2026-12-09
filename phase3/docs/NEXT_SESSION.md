# 다음 세션 시작하면 할 일 (2026-12-04 작성)

지난 세션 상태
- 학생 + 투표(stu_sc_1~5 → `runs/agent_stu_sc5/picks.jsonl`)까지 끝났어요. 표본끼리 Jaccard 0.740, 원래 학생과 Jaccard 0.687.
- 제출 파일(#18)은 아직 만들지 않았어요.
- Gemma 4 26B는 아직 받지 않았어요.
- `runs/`, `data/`, `models/`는 NFS에 있어서 남아 있어요. `/tmp`(재현 폴더 `/tmp/repro`)는 사라져요.
- 지난번에 멈춘 원인은 아마 `find /home/work` 전체 검색이었을 거예요 (NFS 폴더 전체를 훑음). 아래 명령은 범위를 좁히고 시간 제한을 걸었어요.

---

## 1. #18 제출 파일 만들기 (서버 필요 없음, 1분)

고른 결과(picks.jsonl)가 이미 있어서 모델을 다시 부르지 않아요.

```bash
cd /home/work/paperlingo/phase3
python task1/run_agent.py --split eval --mode llm --name agent_stu_sc5 --fill-from runs/base_v2/submission_fixed.jsonl | tail -3
python task1/validate.py runs/agent_stu_sc5/submission.jsonl --split eval | tail -8
```
검사 100%면 `runs/agent_stu_sc5/submission.jsonl`을 PC로 받아 사이트에 #18로 제출해요.
비교 대상: #17 학생 52.3, #16 SC10 52.4.

## 2. GPU 확인과 Gemma 파일 찾기 (각각 몇 초)

```bash
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
ls -lh /home/work/paperlingo/models/ /home/work/cfagent/models/ 2>/dev/null | grep -i gemma
curl -s --max-time 20 https://huggingface.co/api/models/unsloth/gemma-4-26B-A4B-it-GGUF/tree/main \
  | python -c "import sys,json; print([f['path'] for f in json.load(sys.stdin) if 'Q4_K_M' in f['path']])"
```
- 마지막 줄이 20초 안에 끝나지 않거나 오류가 나면, 저장소 이름이 틀렸거나 네트워크 문제예요. 출력을 Claude에게 붙여 주세요.
- 26B Q4_K_M은 약 17GB예요. 학생 서버(:1235)와 CleverFlow 12B 서버(:1234)를 **둘 다 꺼야** 들어가요.

## 3. 받기와 서버 (tmux 0번 창, 받기는 약 5~10분)

```bash
cd /home/work/paperlingo
python -c "from huggingface_hub import hf_hub_download as d; print(d('unsloth/gemma-4-26B-A4B-it-GGUF', 'gemma-4-26B-A4B-it-Q4_K_M.gguf', local_dir='models'))"
/home/work/cfagent/llama.cpp/build/bin/llama-server -m models/gemma-4-26B-A4B-it-Q4_K_M.gguf \
    -c 32768 -np 4 -ngl 99 --jinja --host 127.0.0.1 --port 1236
```
파일 이름은 2단계에서 나온 이름으로 맞춰요. 서버 로그에 `server is listening`이 나오면 준비된 거예요.

## 4. 검증 201편으로 먼저 확인 (tmux 2번 창, 약 5~10분)

```bash
cd /home/work/paperlingo/phase3
curl -sf http://127.0.0.1:1236/health && echo " 서버 OK"
python -c "
import json; ids=set(open('data/distill_ext/val_ids.txt').read().split())
n=0
with open('data/ext_val_papers.jsonl','w') as f:
    for l in open('data/external_papers.jsonl'):
        if json.loads(l)['paper_id'] in ids: f.write(l); n+=1
print(n, '편')"
python task1/run_agent.py --papers data/ext_val_papers.jsonl --name gem_val --mode llm --prompt cot \
    --base-url http://127.0.0.1:1236/v1 --model gemma-4-26b --workers 4 | tail -2
python task1/compare_picks.py runs/gem_val runs/ext_sc5
head -c 600 runs/gem_val/picks.jsonl
```

| Jaccard (4B SC5 교사와 비교) | 의미 | 다음 |
|---|---|---|
| 0.5~0.8 | 다르게 고르지만 엉뚱하지 않아요 | 5단계로 가요 |
| 0.8 이상 | 4B와 거의 같아요 | 섞어도 효과가 작아요. Claude와 상의해요 |
| 0.5 미만, 또는 오류가 많음 | 형식 문제이거나 엉뚱하게 골라요 | 출력을 Claude에게 붙여 줘요 |

참고: 4B 표본끼리는 0.718이었어요.

## 5. 전체 1,792편 (약 40~60분)

```bash
python task1/run_agent.py --papers data/external_papers.jsonl --name gem_ext --mode llm --prompt cot \
    --base-url http://127.0.0.1:1236/v1 --model gemma-4-26b --workers 4 | grep "1792/1792"
python task1/compare_picks.py runs/gem_ext runs/ext_sc5
```

## 6. 섞기 → 학습 데이터 (1분)

4B 표본 5개와 Gemma 결과를 같은 비중으로 섞으려고, Gemma 결과를 5번 넣어요.
이때 출력되는 "표본끼리 Jaccard"는 같은 결과끼리의 비교가 섞여 있어서 의미가 없어요.

```bash
python task1/vote.py runs/ext_sc_1 runs/ext_sc_2 runs/ext_sc_3 runs/ext_sc_4 runs/ext_sc_5 \
    runs/gem_ext runs/gem_ext runs/gem_ext runs/gem_ext runs/gem_ext --out ext_mix
python task1/compare_picks.py runs/ext_mix runs/ext_sc5
python task1/distill_data.py --teacher runs/ext_mix --papers data/external_papers.jsonl --out data/distill_mix
```

## 7. 학습 (Gemma 서버를 끄고, 약 30분)

```bash
python task1/distill_train.py --model /home/work/paperlingo/models/Qwen3-4B-Instruct-2507 \
    --data data/distill_mix --out runs/distill_mix --epochs 2 --merge 2>&1 | tee runs/distill_mix_train.log
```
학습 뒤 GGUF 변환, 학생 서버, 제출 파일 만들기 명령은 학습 결과를 보고 Claude가 드려요
(`#17` 때와 같은 순서이고, 이름만 `distill_mix`로 바꿔요).

## 끝나면

- CleverFlow 12B 서버(:1234)를 다시 켜요.
- #18 점수와 4·5단계 출력을 Claude에게 붙여 줘요.

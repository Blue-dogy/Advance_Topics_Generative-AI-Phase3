"""OpenAI 호환 서버(llama-server, LM Studio, vLLM)에 보내는 최소 클라이언트.

표준 라이브러리만 쓴다 (클러스터에 pip 설치 없이 돌리기 위해).
"""
import json
import time
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    pass


def chat(messages, base_url="http://127.0.0.1:1235/v1", model="local", temperature=0.0,
         max_tokens=1500, schema=None, seed=None, timeout=300, retries=2):
    """응답 텍스트를 돌려준다. schema를 주면 서버가 그 JSON 형식으로만 출력하게 강제한다."""
    body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if seed is not None:
        body["seed"] = seed
    if schema is not None:
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "output", "strict": True, "schema": schema}}
    data = json.dumps(body).encode("utf-8")
    url = base_url.rstrip("/") + "/chat/completions"

    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            choice = out["choices"][0]
            return choice["message"].get("content") or "", choice.get("finish_reason"), out.get("usage", {})
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise LLMError(f"{url}: {last}")

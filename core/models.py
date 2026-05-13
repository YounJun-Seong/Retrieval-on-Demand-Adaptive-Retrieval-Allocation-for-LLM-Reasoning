import os
import time
from dataclasses import dataclass

import requests


@dataclass
class LLMResult:
    text: str
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class OpenAICompatibleClient:
    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY"):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key

    def generate(
        self,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float = 0.0,
    ) -> LLMResult:
        t0 = time.time()
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 1.0,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        timeout_s = int(os.environ.get("ARTC_REQUEST_TIMEOUT", "300"))
        max_retries = int(os.environ.get("ARTC_MAX_RETRIES", "3"))
        backoff_s = float(os.environ.get("ARTC_RETRY_BACKOFF", "2.0"))

        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                resp = requests.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=timeout_s,
                )
                resp.raise_for_status()
                data = resp.json()
                break
            except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as err:
                last_err = err
                if attempt >= max_retries:
                    raise
                time.sleep(backoff_s * (2 ** attempt))
        else:
            if last_err:
                raise last_err

        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        latency_ms = int((time.time() - t0) * 1000)
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))

        return LLMResult(
            text=text,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )


def build_default_clients(
    llm_model: str,
    slm_model: str,
) -> tuple[OpenAICompatibleClient, OpenAICompatibleClient]:
    llm_base = os.environ.get("ARTC_LLM_BASE_URL", "http://localhost:8003/v1")
    slm_base = os.environ.get("ARTC_SLM_BASE_URL", "http://localhost:8000/v1")
    api_key = os.environ.get("ARTC_API_KEY", "EMPTY")
    llm = OpenAICompatibleClient(base_url=llm_base, model=llm_model, api_key=api_key)
    slm = OpenAICompatibleClient(base_url=slm_base, model=slm_model, api_key=api_key)
    return llm, slm


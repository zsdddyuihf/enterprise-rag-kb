"""生成层：OpenAI 兼容协议，可插拔，支持流式输出与多轮上下文。

混合模式：向量化本地完成，生成走这里配置的接口——
云端（千问/DeepSeek 等）或本地 Ollama（http://localhost:11434/v1）
用同一套代码切换，配置存本地 data/settings.json，不进仓库。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import AsyncIterator

import httpx

SETTINGS_FILE = Path(__file__).resolve().parent.parent / "data" / "settings.json"

DEFAULT_SETTINGS = {
    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "api_key": "",
    "model": "qwen4-max",
    "top_k": 5,
    "threshold": 0.35,
}

SYSTEM_PROMPT = """你是企业知识库智能问答助手。严格依据下面提供的参考资料回答问题：
1. 只能使用参考资料中的信息，不得编造资料之外的事实；
2. 引用资料时在句末标注出处编号，如 [1]、[2]；
3. 参考资料不足以回答时，明确说明「知识库中未找到相关信息」，并指出缺什么；
4. 回答简洁、条理清晰，涉及日期、条件、数字时务必准确复述原文。"""


def load_settings() -> dict:
    settings = dict(DEFAULT_SETTINGS)
    if SETTINGS_FILE.exists():
        settings.update(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
    return settings


def save_settings(settings: dict) -> None:
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(settings, ensure_ascii=False, indent=2),
                             encoding="utf-8")


def build_prompt(question: str, hits: list[dict]) -> str:
    refs = "\n\n".join(
        f"[{i + 1}] 来源：《{h['doc_name']}》"
        + (f"· {h['heading']}" if h.get("heading") else "")
        + f"\n{h['text']}"
        for i, h in enumerate(hits)
    )
    return f"参考资料：\n{refs}\n\n问题：{question}"


def _messages(question: str, hits: list[dict],
              history: list[dict] | None) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in (history or [])[-6:]:  # 最近 3 轮上下文，支持追问指代
        msgs.append({"role": "user", "content": turn.get("question", "")})
        msgs.append({"role": "assistant", "content": turn.get("answer", "")})
    msgs.append({"role": "user", "content": build_prompt(question, hits)})
    return msgs


def _check(settings: dict) -> tuple[str, dict]:
    if not settings.get("api_key") and "localhost" not in settings.get("base_url", ""):
        raise RuntimeError("未配置 API Key")
    url = settings["base_url"].rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if settings.get("api_key"):
        headers["Authorization"] = f"Bearer {settings['api_key']}"
    return url, headers


async def generate(question: str, hits: list[dict], settings: dict,
                   history: list[dict] | None = None) -> str:
    url, headers = _check(settings)
    payload = {"model": settings["model"],
               "messages": _messages(question, hits, history),
               "temperature": 0.2}
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


async def generate_stream(question: str, hits: list[dict], settings: dict,
                          history: list[dict] | None = None) -> AsyncIterator[str]:
    """流式生成：逐 token 产出，前端逐字显示。"""
    url, headers = _check(settings)
    payload = {"model": settings["model"],
               "messages": _messages(question, hits, history),
               "temperature": 0.2, "stream": True}
    async with httpx.AsyncClient(timeout=120) as client:
        async with client.stream("POST", url, headers=headers, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    delta = json.loads(data)["choices"][0]["delta"]
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
                if delta.get("content"):
                    yield delta["content"]

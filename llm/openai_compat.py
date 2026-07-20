"""OpenAI 兼容协议实现。

DeepSeek 官方提供 OpenAI 兼容端点 (https://api.deepseek.com)，
OpenAI / GLM (智谱 BigModel) / Moonshot 等同样兼容。
切换提供方只需改 config 中的 base_url 与 model，本类无需修改。
"""
import json
import re

from openai import OpenAI

from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_TIMEOUT
from .base import LLMClient


def parse_json_response(content: str) -> dict:
    """健壮地把模型返回解析为 dict。

    处理三种常见情况：纯 JSON、被 ```json ... ``` 包裹、JSON 前后混入说明文字。
    """
    if not content:
        raise ValueError("模型返回为空")
    text = content.strip()
    # 去除 markdown 代码围栏
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # 退而求其次：截取第一个 {...} 平衡片段
    start = text.find("{")
    if start == -1:
        raise ValueError(f"返回中找不到 JSON 对象: {text[:200]}")
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError(f"返回的 JSON 不平衡: {text[:200]}")


class OpenAICompatClient(LLMClient):
    def __init__(self, api_key=None, base_url=None, model=None, timeout=None):
        self.api_key = api_key or LLM_API_KEY
        self.base_url = base_url or LLM_BASE_URL
        self.model = model or LLM_MODEL
        self.timeout = timeout or LLM_TIMEOUT
        if not self.api_key:
            raise RuntimeError(
                "未配置 LLM_API_KEY。请设置环境变量 LLM_API_KEY 后重试。"
            )
        self._client = OpenAI(
            api_key=self.api_key, base_url=self.base_url, timeout=self.timeout
        )

    def chat_json(self, system_prompt, user_prompt, *, temperature=0.0):
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content
        return parse_json_response(content)

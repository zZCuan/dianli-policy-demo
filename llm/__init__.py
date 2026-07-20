"""LLM 客户端层。

- base.py        : 抽象接口 LLMClient
- openai_compat.py : OpenAI 兼容协议实现（DeepSeek / OpenAI / GLM / Moonshot 均可）

切换 LLM 提供方只需替换这里的具体实现，上层 pipeline 完全不感知。
"""
from .base import LLMClient

__all__ = ["LLMClient"]

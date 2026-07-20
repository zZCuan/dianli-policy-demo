"""LLM 客户端抽象接口。

整个 pipeline 只依赖这个接口，不依赖任何具体 SDK。
新增提供方（如 Anthropic 原生 SDK、本地推理）只需实现 chat_json。
"""
from abc import ABC, abstractmethod


class LLMClient(ABC):
    @abstractmethod
    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
    ) -> dict:
        """以 system + user 两段提示调用模型，要求其返回 JSON，并解析为 dict。

        实现需自行保证：
        - 强制 JSON 输出（response_format 或等价手段）
        - 去除可能存在的 markdown 代码围栏
        - 解析失败时抛出明确异常
        """
        raise NotImplementedError

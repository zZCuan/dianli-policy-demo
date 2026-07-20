"""步骤 2：文本 -> 大模型 -> 抽取 JSON (ExtractionResult)。

本阶段只做"调用 LLM + 校验契约"，不解析公式语义。
改抽取提示词不影响这里；改这里不影响 processor（只要仍产出合法 ExtractionResult）。
"""
from config import LLM_EXTRACT_TEMPERATURE
from llm.base import LLMClient
from prompts import extract as extract_prompt
from schemas import validate_extraction


class Extractor:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def extract(self, text: str) -> dict:
        system = extract_prompt.SYSTEM_PROMPT
        user = extract_prompt.build_user_prompt(text)
        result = self.llm.chat_json(
            system, user, temperature=LLM_EXTRACT_TEMPERATURE
        )
        errs = validate_extraction(result)
        if errs:
            raise ValueError("抽取结果不符合契约: " + "; ".join(errs))
        result.setdefault("source_text", text[:200])
        return result

"""封装：用户初始化政策文本 + 叶子输入，run() 跑完整条流水线。

PolicySimulator 把 LLM 客户端、数据供给器、可视化器、Pipeline 的构造
全部收拢在内部，上层只需：

    sim = PolicySimulator(text, inputs)
    result = sim.run()

其中 text 为政策原文（含 LaTeX 公式），inputs 为叶子输入字典（按变量
LaTeX symbol 为键，含标量、时间序列数组、函数型变量）。

默认从 config 中的环境变量构造 LLM 与可视化器；若需替换组件（换 LLM
提供方、换可视化库），可在构造时显式传入 llm / visualizer，类本身与
内部各阶段（Pipeline / Extractor / ... / Executor）的解耦特性不变。
"""
from typing import Optional

import config
from input_data import InputProvider
from llm.base import LLMClient
from llm.openai_compat import OpenAICompatClient
from pipeline import Pipeline
from viz.base import Visualizer
from viz.matplotlib_viz import MatplotlibVisualizer


class PolicySimulator:
    def __init__(
        self,
        text: str,
        inputs: dict,
        llm: Optional[LLMClient] = None,
        visualizer: Optional[Visualizer] = None,
    ):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text 必须是非空字符串（政策原文）")
        if not isinstance(inputs, dict) or not inputs:
            raise ValueError("inputs 必须是非空字典（叶子输入，按 symbol 为键）")

        self.text = text
        self.inputs = inputs
        self.llm = llm or self._build_default_llm()
        self.data_provider = InputProvider(inputs)
        self.visualizer = visualizer or MatplotlibVisualizer()
        self._pipeline = Pipeline(self.llm, self.data_provider, self.visualizer)

    @staticmethod
    def _build_default_llm() -> LLMClient:
        if not config.is_llm_configured():
            raise RuntimeError(
                "未配置 LLM_API_KEY。请设置环境变量 LLM_API_KEY 后重试：\n"
                "  export LLM_API_KEY=sk-xxx\n"
                "  export LLM_BASE_URL=https://api.deepseek.com  # 可选\n"
                "  export LLM_MODEL=deepseek-chat                 # 可选"
            )
        return OpenAICompatClient()

    def run(self) -> dict:
        """运行完整流水线：抽取 -> 处理 -> 生成代码 -> 执行 -> 可视化。

        返回结构同 Pipeline.run：
        {text, extraction, processed, code, execution, plots}
        """
        return self._pipeline.run(self.text)

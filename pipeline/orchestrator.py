"""流水线编排。

这是唯一"知道阶段顺序"的地方。各阶段通过 JSON 串联、互不 import 实现，
因此替换某个阶段（如换 LLM、换可视化库）只动这里的构造，不动阶段本身。
"""
from typing import Optional

from llm.base import LLMClient
from viz.base import Visualizer

from .code_generator import CodeGenerator
from .executor import Executor
from .extractor import Extractor
from .processor import Processor


class Pipeline:
    def __init__(
        self,
        llm: LLMClient,
        data_provider,
        visualizer: Visualizer,
        executor: Optional[Executor] = None,
    ):
        self.extractor = Extractor(llm)
        self.processor = Processor()
        self.code_generator = CodeGenerator(llm)
        self.data_provider = data_provider
        self.visualizer = visualizer
        self.executor = executor or Executor(data_provider)

    def run(self, text: str) -> dict:
        """text(字符串) -> 抽取 -> 处理 -> 生成代码 -> 执行 -> 可视化。"""
        extraction = self.extractor.extract(text)
        processed = self.processor.process(extraction)
        code_result = self.code_generator.generate(processed)
        execution = self.executor.execute(code_result)
        try:
            plots = self.visualizer.visualize(execution)
        except Exception as e:  # 可视化失败不应影响数值结果
            plots = []
            execution["viz_error"] = f"{type(e).__name__}: {e}"
        return {
            "text": text,
            "extraction": extraction,
            "processed": processed,
            "code": code_result,
            "execution": execution,
            "plots": plots,
        }

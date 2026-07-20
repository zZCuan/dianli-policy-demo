"""可视化抽象接口。

执行器产出的 ExecutionResult 是本接口的唯一输入，因此可视化与执行过程解耦。
"""
from abc import ABC, abstractmethod


class Visualizer(ABC):
    @abstractmethod
    def visualize(self, execution_result: dict) -> list:
        """根据执行结果生成图表，返回产物路径(或描述)列表。"""
        raise NotImplementedError

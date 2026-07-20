"""可视化层。

- base.py            : 抽象接口 Visualizer
- matplotlib_viz.py  : matplotlib 实现（输出 PNG）

换绘图库（plotly/pyecharts 等）只需新增一个实现并替换注入，pipeline 不变。
"""
from .base import Visualizer

__all__ = ["Visualizer"]

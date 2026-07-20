"""通用有向图工具，不含任何电力/业务知识。

执行器需要按依赖顺序执行多个公式，这里提供一个纯粹的拓扑排序。
逻辑与领域解耦：本模块不知道"公式"是什么，只对 (key -> [依赖key]) 排序。
"""
from typing import Callable, Iterable, List, TypeVar

T = TypeVar("T")


class CycleError(RuntimeError):
    """图中存在环。"""


def topo_sort(
    items: Iterable[T],
    key_of: Callable[[T], str],
    deps_of: Callable[[T], Iterable[str]],
) -> List[T]:
    """按依赖关系对 items 做拓扑排序。

    若 A 依赖 B，则 B 排在 A 之前。依赖指向的 key 不在 items 中时，
    静默跳过（视为外部输入）。
    """
    items = list(items)
    nodes = {key_of(it): it for it in items}
    seq = list(nodes.keys())  # 原始顺序，用于稳定排序

    # graph[k] = k 所依赖的、且存在于集合内的 key 列表
    graph: dict[str, list[str]] = {
        k: [d for d in deps_of(it) if d in nodes] for k, it in nodes.items()
    }
    # 入度 = 依赖数
    indeg = {k: len(deps) for k, deps in graph.items()}

    ready = sorted([k for k, d in indeg.items() if d == 0], key=seq.index)
    order: List[T] = []

    while ready:
        k = ready.pop(0)
        order.append(nodes[k])
        # 凡是依赖 k 的节点，入度 -1
        for other_k, deps in graph.items():
            if k in deps:
                indeg[other_k] -= 1
                if indeg[other_k] == 0:
                    ready.append(other_k)
        ready.sort(key=seq.index)

    if len(order) != len(nodes):
        remaining = [k for k in nodes if nodes[k] not in order]
        raise CycleError(f"依赖图中存在环，无法排序，涉及节点: {remaining}")
    return order

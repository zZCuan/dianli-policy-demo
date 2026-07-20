"""用户提供的数据供给层。

叶子输入（非任何公式产出的输入变量）的取值全部来自用户在 main.py 中
提供的 INPUTS 字典（以变量 LaTeX symbol 为键）。本类只负责"按 symbol
查表并翻译成 codegen 所需的 python_name -> 值"，不做任何模拟/生成。

执行器仍按 build(leaf_inputs) -> dict 契约调用它，因此换数据源（CSV /
数据库 / API）时只要实现同一契约，执行器一行不改。

symbol 对齐说明：LLM 在抽取/代码生成两阶段写出的 symbol 可能不完全一致
（空格、中文逗号、函数记号尾巴 C_i vs C_i(·) vs C_i(P) 等）。本类对双方
symbol 做 _norm 归一化后再比对，故用户在 DEFAULT_INPUTS 里写 C_i 或
C_{核定成本,i} 都能对上 LLM 写出的 C_i / C_i(·) / C_{核定成本, i}。
"""
import re

import numpy as np


def _norm(symbol: str) -> str:
    """归一化 LaTeX symbol，便于跨阶段对齐。"""
    if not isinstance(symbol, str):
        return ""
    s = symbol.strip()
    # 去掉函数记号尾巴：C_i(·) / C_i(P) / C_i(...) -> C_i
    s = re.sub(r"\s*\([^)]*\)\s*$", "", s)
    # 去全部空白（含 LaTeX 花括号内的空格）
    s = re.sub(r"\s+", "", s)
    # 统一中文逗号 -> 英文逗号
    s = s.replace("，", ",")
    return s


class InputProvider:
    def __init__(self, values: dict):
        # 归一化键 -> 原始值
        self._values = {_norm(k): v for k, v in values.items()}

    def build(self, leaf_inputs: list) -> dict:
        data = {}
        missing = []
        for p in leaf_inputs:
            sym = _norm(p.get("symbol", ""))
            if sym in self._values:
                data[p["python_name"]] = self._coerce(self._values[sym])
            else:
                missing.append(p.get("symbol", ""))
        if missing:
            raise ValueError(
                "缺少叶子输入的取值（按归一化 symbol 对齐）。缺少: "
                + ", ".join(repr(s) for s in missing)
                + "  |  已提供: "
                + ", ".join(repr(k) for k in self._values.keys())
                + "\n提示：检查 DEFAULT_INPUTS 的 symbol 是否与上面缺少的一致；"
                  "带空格/逗号差异通常能自动对齐，若仍对不上请把键改成上面缺少的写法。"
            )
        return data

    @staticmethod
    def _coerce(v):
        # 列表 -> numpy 数组；callable 与标量原样保留
        if isinstance(v, list):
            return np.array(v, dtype=float)
        return v

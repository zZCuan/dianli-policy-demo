"""各阶段之间传递的 JSON 数据契约，以及作用于这些契约的纯函数。

设计原则：每个阶段只认这里定义的 dict 结构，不直接 import 其它阶段的实现。
改某个阶段的内部逻辑，只要仍产出符合契约的 dict，下游无需改动。

契约概览（均用 Python dict 表示，可整体 json 序列化）：

  ExtractionResult   = extractor 的输出（大模型抽取公式）
  ProcessedResult     = processor 的输出（校验 + 依赖图 + 类型推断后的增强版）
  CodeResult          = code_generator 的输出（每个公式一段可执行代码）
  ExecutionResult     = executor 的输出（实际执行后的数值结果）

各结构的具体字段见下方 validate 函数中的断言，它们就是契约的权威定义。
"""
from __future__ import annotations

import re
from typing import Any

VALID_ROLES = {"input", "output", "intermediate"}
VALID_KINDS = {"scalar", "array", "function"}


# --------------------------------------------------------------------------
# 通用小工具
# --------------------------------------------------------------------------
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def is_valid_identifier(s: str) -> bool:
    return isinstance(s, str) and bool(_IDENT_RE.match(s))


def _has_time_index(symbol: str) -> bool:
    """启发式判断该符号是否带时间下标 t（用于推断 array 类型）。

    例如 P_{实时,i,t} 、Q_{上网,i,t} 视为时间序列；d_i 、C_{核定成本,i} 视为标量。
    仅作"提示"，最终类型由 codegen 决定。
    """
    if not symbol:
        return False
    # 形如 "...,t" 或 "...,t}" 或 "..._t"
    return bool(re.search(r"[,{} ]t[,}]?\s*$", symbol)) or ",t" in symbol or "_t" in symbol


def infer_kind(variable: dict, formula_notes: str = "") -> str:
    """根据变量信息推断 kind: scalar | array | function。仅作提示。"""
    symbol = variable.get("symbol", "")
    desc = variable.get("description", "") or ""
    name = variable.get("name", "") or ""
    variable_text = f"{symbol} {name} {desc}"
    # 只根据当前变量自身的名称/释义判定，不能因为同一公式中存在另一个
    # 函数变量，就把所有变量都标记为 function。
    if any(k in variable_text for k in ("曲线", "函数", "function")):
        return "function"
    # 若当前符号在公式中确实以 f(...) 形式被调用，也应判定为函数。
    compact_symbol = re.sub(r"\s+", "", str(symbol))
    compact_formula = re.sub(r"\s+", "", str(formula_notes or ""))
    compact_formula = compact_formula.replace(r"\left", "").replace(r"\right", "")
    if compact_symbol:
        bare_symbol = re.sub(r"\([^()]*\)$", "", compact_symbol)
        if bare_symbol and re.search(re.escape(bare_symbol) + r"\(", compact_formula):
            return "function"
    if _has_time_index(symbol):
        return "array"
    return "scalar"


# --------------------------------------------------------------------------
# 契约 1: ExtractionResult
# --------------------------------------------------------------------------
def validate_extraction(obj: Any) -> list[str]:
    """校验 extractor 输出。返回错误信息列表，空列表表示合法。"""
    errs: list[str] = []
    if not isinstance(obj, dict):
        return ["顶层必须是 dict"]
    if not isinstance(obj.get("formulas"), list):
        return ["缺少 formulas 列表"]
    for i, f in enumerate(obj["formulas"]):
        pfx = f"formulas[{i}]"
        if not isinstance(f, dict):
            errs.append(f"{pfx} 必须是 dict")
            continue
        for k in ("id", "name", "latex", "variables"):
            if k not in f:
                errs.append(f"{pfx} 缺少字段 {k}")
        if "id" in f and not isinstance(f["id"], str):
            errs.append(f"{pfx}.id 必须是字符串")
        if not isinstance(f.get("variables", []), list):
            errs.append(f"{pfx}.variables 必须是列表")
        else:
            for j, v in enumerate(f["variables"]):
                vpfx = f"{pfx}.variables[{j}]"
                if not isinstance(v, dict) or "symbol" not in v:
                    errs.append(f"{vpfx} 必须含 symbol")
                elif v.get("role") and v["role"] not in VALID_ROLES:
                    errs.append(f"{vpfx}.role 非法: {v['role']}")
        if not isinstance(f.get("dependencies", []), list):
            errs.append(f"{pfx}.dependencies 必须是列表")
    return errs


# --------------------------------------------------------------------------
# 契约 2: CodeResult
# --------------------------------------------------------------------------
def validate_code_result(obj: Any) -> list[str]:
    """校验 code_generator 输出。"""
    errs: list[str] = []
    if not isinstance(obj, dict):
        return ["顶层必须是 dict"]
    if not isinstance(obj.get("formulas"), list):
        return ["缺少 formulas 列表"]
    for i, f in enumerate(obj["formulas"]):
        pfx = f"formulas[{i}]"
        if not isinstance(f, dict):
            errs.append(f"{pfx} 必须是 dict")
            continue
        for k in ("id", "code", "entry_function", "input_params", "output_params"):
            if k not in f:
                errs.append(f"{pfx} 缺少字段 {k}")
        if "entry_function" in f and not is_valid_identifier(f["entry_function"]):
            errs.append(f"{pfx}.entry_function 不是合法标识符: {f.get('entry_function')}")
        for j, p in enumerate(f.get("input_params", [])):
            if not isinstance(p, dict) or "python_name" not in p:
                errs.append(f"{pfx}.input_params[{j}] 必须含 python_name")
            elif not is_valid_identifier(p["python_name"]):
                errs.append(f"{pfx}.input_params[{j}].python_name 非法: {p['python_name']}")
            if p.get("kind") and p["kind"] not in VALID_KINDS:
                errs.append(f"{pfx}.input_params[{j}].kind 非法: {p.get('kind')}")
        for j, p in enumerate(f.get("output_params", [])):
            if not isinstance(p, dict) or "python_name" not in p:
                errs.append(f"{pfx}.output_params[{j}] 必须含 python_name")
            elif not is_valid_identifier(p["python_name"]):
                errs.append(f"{pfx}.output_params[{j}].python_name 非法: {p['python_name']}")
    return errs

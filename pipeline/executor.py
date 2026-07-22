"""步骤 5：本地执行生成代码，返回 ExecutionResult。

解耦关键：
- 执行器只认 CodeResult 契约 + compute_<id>(data)->dict 约定，不关心公式语义。
- 公式间依赖由 dependencies 自动拓扑排序；前一公式的输出会回填进 data，
  供依赖它的公式直接读取——因此每个 compute 函数彼此独立、互不感知。
- 叶子输入（非任何公式产出）由 data_provider 提供（值来自用户输入）；中间量不重复生成。

安全：在受限命名空间内 exec（屏蔽 open/eval/import 等），并用信号超时兜死循环。
这是演示级沙箱，生产环境应改用子进程/容器隔离（替换本类即可，上层不变）。
"""
import builtins
import math
import signal

import numpy as np

from config import EXEC_TIMEOUT_SEC
from graph import CycleError, topo_sort

# 屏蔽危险内建
_DANGEROUS = {
    "open", "exec", "eval", "compile", "__import__", "globals", "locals",
    "vars", "input", "breakpoint", "exit", "quit", "memoryview",
    "getattr", "setattr", "delattr",
}

# 允许生成代码 import 的模块白名单
_ALLOWED_IMPORTS = {"numpy", "math", "cmath", "statistics", "itertools", "functools", "pandas"}
_REAL_IMPORT = builtins.__import__


def _safe_import(name, *args, **kwargs):
    if name not in _ALLOWED_IMPORTS:
        raise ImportError(f"沙箱禁止导入模块: {name}")
    return _REAL_IMPORT(name, *args, **kwargs)


class _ExecTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _ExecTimeout()


class Executor:
    def __init__(self, data_provider, timeout=None):
        self.data_provider = data_provider
        self.timeout = timeout or EXEC_TIMEOUT_SEC

    # ------------------------------------------------------------------
    def execute(self, code_result: dict) -> dict:
        formulas = list(code_result.get("formulas", []))

        try:
            order = topo_sort(
                formulas,
                key_of=lambda f: f["id"],
                deps_of=lambda f: f.get("dependencies", []),
            )
        except CycleError as e:
            return self._fail_all(formulas, f"依赖存在环: {e}")

        # 所有公式产出过的变量名
        produced = set()
        for f in formulas:
            for o in f.get("output_params", []):
                produced.add(o["python_name"])

        # 叶子输入：出现在 input_params 但未被任何公式产出
        leaf_inputs, seen = [], set()
        for f in formulas:
            for p in f.get("input_params", []):
                nm = p["python_name"]
                if nm in produced or nm in seen:
                    continue
                seen.add(nm)
                leaf_inputs.append(p)

        # 变量元信息（供可视化打标签）
        variables = {}
        for f in formulas:
            for p in f.get("input_params", []):
                variables.setdefault(
                    p["python_name"], {**p, "formula_id": f["id"], "direction": "input"}
                )
            for o in f.get("output_params", []):
                variables[o["python_name"]] = {
                    **o, "formula_id": f["id"], "direction": "output"
                }

        # 生成样本数据 -> 初始 data
        data = self.data_provider.build(leaf_inputs)

        results = []
        for f in order:
            r = self._run_one(f, data)
            results.append(r)
            if r["success"]:
                data.update(r["outputs"])

        return {
            "order": [f["id"] for f in order],
            "variables": variables,
            "results": results,
            "data": data,
        }

    # ------------------------------------------------------------------
    def _run_one(self, formula: dict, data: dict) -> dict:
        ns = self._safe_namespace()
        code = formula["code"]
        fid = formula["id"]
        try:
            exec(compile(code, f"<gen:{fid}>", "exec"), ns)
        except Exception as e:  # 编译期错误
            return {"formula_id": fid, "success": False,
                    "error": f"编译失败: {type(e).__name__}: {e}", "outputs": {}}

        fn = ns.get(formula["entry_function"])
        if not callable(fn):
            return {"formula_id": fid, "success": False,
                    "error": f"入口函数 {formula['entry_function']} 未定义", "outputs": {}}

        try:
            call_data = self._normalize_index_sets(formula, data)
            try:
                out = self._call_timed(fn, call_data)
            except IndexError as exc:
                # 若模型只给了 D_t 一类符号、没有写清“时段集合”，首次
                # 调用可能仍把浮点数组用于索引。仅在出现该特定 NumPy
                # 错误时扩大识别范围并重试一次。
                if "arrays used as indices" not in str(exc):
                    raise
                retry_data = self._normalize_index_sets(
                    formula, data, include_symbolic_sets=True
                )
                if retry_data is data:
                    raise
                out = self._call_timed(fn, retry_data)
        except _ExecTimeout:
            return {"formula_id": fid, "success": False,
                    "error": f"执行超时(>{self.timeout}s)", "outputs": {}}
        except Exception as e:
            return {"formula_id": fid, "success": False,
                    "error": f"{type(e).__name__}: {e}", "outputs": {}}

        if not isinstance(out, dict):
            return {"formula_id": fid, "success": False,
                    "error": f"入口函数应返回 dict，实际返回 {type(out).__name__}", "outputs": {}}
        return {"formula_id": fid, "success": True, "outputs": out, "error": None}

    @staticmethod
    def _normalize_index_sets(
        formula: dict, data: dict, include_symbolic_sets: bool = False
    ) -> dict:
        """把集合型时段变量转换成可用于数组索引的整数位置。

        大模型生成的求和代码可能形如 ``values[D_t]``。时序界面产生的
        ``D_t`` 是浮点数组，而 NumPy 不允许浮点数组作为下标。对名称明确
        表示“时段集合/索引集合”的输入，将非零位置转换为整数索引；普通
        功率、电价等浮点序列保持不变。
        """
        normalized = data
        for param in formula.get("input_params", []):
            python_name = str(param.get("python_name", "") or "")
            name_text = " ".join(
                str(param.get(key, "") or "")
                for key in ("name", "description", "symbol")
            )
            is_index_set = any(
                keyword in name_text
                for keyword in ("时段集合", "时段集", "索引集合", "有效时段", "偏差时段")
            )
            if include_symbolic_sets:
                is_index_set = is_index_set or (
                    python_name.startswith("D_") and param.get("kind") == "array"
                )
            if not is_index_set or python_name not in data:
                continue

            value = data[python_name]
            if callable(value) or np.isscalar(value):
                continue
            array = np.asarray(value)
            if array.dtype == np.bool_ or np.issubdtype(array.dtype, np.integer):
                continue

            if normalized is data:
                normalized = dict(data)
            finite_nonzero = np.isfinite(array) & (array != 0)
            normalized[python_name] = np.flatnonzero(finite_nonzero)
        return normalized

    def _call_timed(self, fn, data):
        # signal.alarm 仅在主线程可用；非主线程退化为无超时
        try:
            old = signal.signal(signal.SIGALRM, _alarm_handler)
            signal.setitimer(signal.ITIMER_REAL, self.timeout)
            try:
                return fn(data)
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old)
        except (ValueError, OSError):
            return fn(data)

    def _safe_namespace(self) -> dict:
        safe = {
            k: v for k, v in builtins.__dict__.items()
            if not k.startswith("__") and k not in _DANGEROUS
        }
        # 受限 __import__：仅允许白名单模块
        safe["__import__"] = _safe_import
        ns = {"__builtins__": safe}
        ns["np"] = np
        ns["numpy"] = np
        ns["math"] = math
        return ns

    def _fail_all(self, formulas, msg):
        return {
            "order": [],
            "variables": {},
            "results": [{"formula_id": f["id"], "success": False,
                         "error": msg, "outputs": {}} for f in formulas],
            "data": {},
        }

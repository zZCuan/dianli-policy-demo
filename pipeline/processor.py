"""步骤 3：校验并增强抽取结果 -> ProcessedResult。

纯本地变换，不调用 LLM。负责：
- 契约校验；
- 为每个变量推断类型提示 kind_hint (scalar/array/function)，供 codegen 参考；
- 依据 dependencies 做拓扑排序，提前发现环，并把执行顺序写入 order。

ProcessedResult 是 ExtractionResult 的超集，直接交给 code_generator。
"""
from copy import deepcopy

from graph import CycleError, topo_sort
from schemas import infer_kind, validate_extraction


class Processor:
    def process(self, extraction: dict) -> dict:
        errs = validate_extraction(extraction)
        if errs:
            raise ValueError("抽取结果不符合契约: " + "; ".join(errs))

        out = deepcopy(extraction)
        for f in out.get("formulas", []):
            formula_context = " ".join(
                str(f.get(key, "") or "") for key in ("latex", "notes")
            )
            for v in f.get("variables", []):
                # 不覆盖 codegen/上游已有的 kind，仅作提示
                v.setdefault("kind_hint", infer_kind(v, formula_context))

        try:
            order = topo_sort(
                out["formulas"],
                key_of=lambda f: f["id"],
                deps_of=lambda f: f.get("dependencies", []),
            )
        except CycleError as e:
            raise ValueError(f"公式依赖存在环: {e}") from e
        out["order"] = [f["id"] for f in order]
        return out

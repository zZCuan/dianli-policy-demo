"""步骤 4：ProcessedResult -> 大模型 -> 代码 JSON (CodeResult)。

只做"调用 LLM + 校验契约"。生成代码须遵守 compute_<id>(data)->dict 约定，
该约定在 prompts/codegen.py 中以自然语言描述，是执行器与生成代码之间唯一耦合点。
"""
from config import LLM_CODEGEN_TEMPERATURE
from llm.base import LLMClient
from prompts import codegen as codegen_prompt
from schemas import infer_kind, validate_code_result


class CodeGenerator:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def generate(self, processed: dict) -> dict:
        system = codegen_prompt.SYSTEM_PROMPT
        user = codegen_prompt.build_user_prompt(processed)
        result = self.llm.chat_json(
            system, user, temperature=LLM_CODEGEN_TEMPERATURE
        )
        self._normalize_input_kinds(processed, result)
        errs = validate_code_result(result)
        errs.extend(self._validate_alignment(processed, result))
        if errs:
            raise ValueError("代码结果不符合契约: " + "; ".join(errs))
        return result

    @staticmethod
    def _symbol_key(value: object) -> str:
        return "".join(str(value or "").split()).replace(r"\left", "").replace(r"\right", "")

    @classmethod
    def _normalize_input_kinds(cls, processed: dict, result: dict) -> None:
        """用政策抽取阶段的逐变量判定校正模型生成的输入类型。

        典型场景：公式同时包含报价函数 C_i(P) 和标量核定成本。
        模型偶尔会把两者都标为 function；这里以源变量为准，避免运行时
        出现“函数与浮点数比较”的 TypeError。
        """
        source_formulas = {
            formula.get("id"): formula
            for formula in processed.get("formulas", [])
        }
        global_hints: dict[str, str] = {}
        for formula in processed.get("formulas", []):
            context = " ".join(
                str(formula.get(key, "") or "") for key in ("latex", "notes")
            )
            for variable in formula.get("variables", []):
                symbol_key = cls._symbol_key(variable.get("symbol"))
                if symbol_key:
                    global_hints[symbol_key] = variable.get("kind_hint") or infer_kind(
                        variable, context
                    )

        for generated_formula in result.get("formulas", []):
            source = source_formulas.get(generated_formula.get("id"), {})
            context = " ".join(
                str(source.get(key, "") or "") for key in ("latex", "notes")
            )
            local_variables = {
                cls._symbol_key(variable.get("symbol")): variable
                for variable in source.get("variables", [])
            }
            for param in generated_formula.get("input_params", []):
                symbol_key = cls._symbol_key(param.get("symbol"))
                source_variable = local_variables.get(symbol_key)
                if source_variable is not None:
                    param["kind"] = source_variable.get("kind_hint") or infer_kind(
                        source_variable, context
                    )
                elif symbol_key in global_hints:
                    param["kind"] = global_hints[symbol_key]
                else:
                    param["kind"] = infer_kind(param, context)

    @staticmethod
    def _validate_alignment(processed: dict, result: dict) -> list[str]:
        """确保每段生成代码与一个来源公式严格一一对应。"""
        errors: list[str] = []
        source_ids = [f.get("id") for f in processed.get("formulas", [])]
        generated = result.get("formulas", [])
        generated_ids = [f.get("id") for f in generated]

        if len(generated_ids) != len(set(generated_ids)):
            errors.append("生成代码包含重复公式 ID")
        missing = [item for item in source_ids if item not in generated_ids]
        extra = [item for item in generated_ids if item not in source_ids]
        if missing:
            errors.append("缺少公式代码: " + ", ".join(map(str, missing)))
        if extra:
            errors.append("出现未知公式代码: " + ", ".join(map(str, extra)))

        symbol_names: dict[str, str] = {}
        for formula in generated:
            formula_id = formula.get("id")
            expected_entry = f"compute_{formula_id}"
            if formula.get("entry_function") != expected_entry:
                errors.append(
                    f"公式 {formula_id} 的入口函数应为 {expected_entry}，"
                    f"实际为 {formula.get('entry_function')}"
                )
            if f"def {expected_entry}(" not in formula.get("code", ""):
                errors.append(f"公式 {formula_id} 的代码未定义入口函数 {expected_entry}")
            for item in formula.get("input_params", []) + formula.get("output_params", []):
                symbol = "".join(str(item.get("symbol", "")).split())
                python_name = item.get("python_name", "")
                if symbol in symbol_names and symbol_names[symbol] != python_name:
                    errors.append(
                        f"政策符号 {item.get('symbol')} 的 Python 名称不一致: "
                        f"{symbol_names[symbol]} / {python_name}"
                    )
                elif symbol:
                    symbol_names[symbol] = python_name
        return errors

"""代码生成阶段提示词。

强制约定 compute_<id>(data) -> dict 的调用契约：
- 函数只从 data 字典按 python_name 读取所需变量，算完返回 {输出名: 值}；
- 中间量（依赖公式的输出）运行时已合并进 data，函数无需关心其来源；
- t-1 下标变量由 t 变量移位得到，不单独声明为输入。

这一契约是执行器与生成代码之间的唯一耦合点。改写生成逻辑只要仍遵守它，
执行器一行都不用改。
"""
import json

ALIGNMENT_RULES = """
STRICT SOURCE-TO-CODE ALIGNMENT:
- Generate exactly one code item for every source formula, with no missing, extra, or duplicate formula IDs.
- Preserve every source formula id exactly. Do not translate, rename, merge, or split formula IDs.
- entry_function must be exactly compute_<source_formula_id>, and code must define that exact function.
- Every input_params/output_params item must preserve the original policy symbol in `symbol`.
- One policy symbol must always map to one stable ASCII snake_case python_name across all formulas.
- The code body must implement the LaTeX expression belonging to the same formula ID.
"""

SYSTEM_PROMPT = """你是 Python 工程师。用户会给你一段 JSON，描述若干电力市场公式（含变量、依赖关系、LaTeX）。
请为每个公式生成可独立执行的 Python 代码，严格遵守下面的调用契约。

调用契约（务必严格遵守）：
1. 每个公式生成一个函数：
     def compute_<id>(data: dict) -> dict
   - id 即输入 JSON 中该公式的 id；函数名 = "compute_" + id。
2. 函数从 data 字典按"python 标识符"读取所需变量；用 data["xxx"] 取值。
3. 凡是其它公式（dependencies）产出的中间量，运行时已被合并进 data，直接读取即可，不要重复计算。
4. 带时间下标 t 的变量是 numpy 数组；公式尽量向量化（不要写 Python for 循环逐时段算）。
5. 形如 X_{t-1} 的"上一时段"量，由 X_t 移位得到，例如：
     import numpy as np
     X_prev = np.empty_like(X, dtype=float)
     X_prev[0] = X[0]
     X_prev[1:] = X[:-1]
   不要把 t-1 变量声明为单独输入。
6. 函数型变量（如报价曲线 C_i）按函数调用：data["C_i"](P_avg)，返回值可能是标量或数组。
7. 对 ``t∈D``、``Σ_{t∈D}`` 这类时段集合求和，D 是索引集合或布尔掩码，不是普通浮点序列：
   - 若求和项在集合外本来就是 0，优先直接使用 np.sum(values)，不要把 D 声明为额外输入；
   - 必须使用 D 时，先规范为布尔掩码或整数索引，禁止用浮点数组直接执行 values[D]。
8. 只能使用 numpy(别名 np)、math；禁止任何 I/O、import os/sys/subprocess、网络、文件操作。
9. 函数结尾 return 一个 dict，键为各输出变量的 python 标识符，值为计算结果。

命名与映射要求：
- 为每个变量取一个稳定的 python 标识符（python_name）：必须是合法的英文 snake_case，
  只能含 ASCII 字母、数字、下划线，且首字符为字母或下划线。**严禁出现任何中文字符**
  （不要写 C_核定成本_i 这类带中文的名字）。对含中文的 symbol，用拼音或语义缩写转成纯英文，
  例如：C_{核定成本,i} -> C_heding_i；Q_{上网,i,t} -> Q_shangwang_it；
  P_{实时,i,t} -> P_shishi_it；LMP_{实时,i,t} -> LMP_shishi_it；
  C_{成本,i,t} -> C_chengben_it；R_{燃煤执行偏差,i,t} -> R_ranmei_piancha_it；
  d_i -> d_i；C_i -> C_i。
- 同一 symbol 在不同公式中出现的 python_name 必须完全一致（否则执行时无法对齐依赖）。
- input_params / output_params 中每一项都要给出：python_name、symbol(原 LaTeX)、unit、kind(scalar|array|function)、name(中文)、role(input|output|intermediate)。

输出严格 JSON（不要输出 JSON 以外内容）：
{
  "formulas": [
    {
      "id": "与输入一致的 id",
      "code": "def compute_xxx(data):\\n    ...\\n    return {...}",
      "entry_function": "compute_xxx",
      "input_params": [
        {"python_name": "...", "symbol": "...", "unit": "...", "kind": "scalar|array|function", "name": "...", "role": "input|intermediate"}
      ],
      "output_params": [
        {"python_name": "...", "symbol": "...", "unit": "...", "name": "...", "role": "output"}
      ],
      "dependencies": ["..."]
    }
  ]
}

注意：input_params 应包含本函数实际从 data 读取的全部变量（含来自依赖的中间量）；
但不要包含 t-1 变量（它们由 t 变量内部移位得到）。
"""


def build_user_prompt(processed: dict) -> str:
    """把 processed 结果序列化为用户消息。"""
    return (
        ALIGNMENT_RULES
        + "\n请根据下面这段公式描述 JSON，按约定生成代码，并输出 JSON：\n\n"
        + json.dumps(processed, ensure_ascii=False, indent=2)
        + "\n\n请仅输出 JSON 对象。"
    )

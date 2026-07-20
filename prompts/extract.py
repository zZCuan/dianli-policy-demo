"""抽取阶段提示词。

要求大模型把政策文本（含 LaTeX 公式）拆成若干"原子公式"，
每个公式带：id、名称、LaTeX、描述、变量(含 role)、依赖(其它公式 id)、备注。
子公式（如 Q_实时、C_成本）作为独立的顶层公式，并通过 dependencies 串联，
这样执行器才能按依赖顺序自动编排。
"""
import json

SYSTEM_PROMPT = """你是电力市场政策与数学公式抽取专家。用户会给你一段电力市场政策文本（其中含 LaTeX 公式），
请把它拆解为若干"原子公式"，输出严格的 JSON。

拆解规则：
1. 每个可独立计算的公式（包括中间量，如实时结算电量、机组成本等）都作为 formulas 数组中的一个顶层条目。
2. 若公式 A 用到了公式 B 的输出，则在 A 的 dependencies 里写 B 的 id。
3. 变量 role 取值：input（外部给定数据）、output（本公式产出）、intermediate（由其它公式产出、本公式消费）。
4. id 用英文 snake_case，稳定唯一；变量 symbol 保留原始 LaTeX 记号（含中文也保留）。
5. 形如 P_{t-1} 的"上一时段"变量不要单独列为输入变量，在 notes 中说明它由对应 t 变量移位得到即可。
6. 若某变量是关于出力的函数（如电能量报价曲线 C_i(P)），在 notes 中注明"C_i 为函数型变量"。

输出 JSON 结构（严格遵循，不要输出任何 JSON 之外的内容）：
{
  "source_text": "原文摘要",
  "topic": "主题",
  "formulas": [
    {
      "id": "snake_case 标识",
      "name": "中文名称",
      "latex": "原始 LaTeX",
      "description": "该公式计算什么",
      "variables": [
        {"symbol": "LaTeX 符号", "name": "中文名", "unit": "单位(可空)", "role": "input|output|intermediate", "description": "说明"}
      ],
      "dependencies": ["依赖的其它 formula id"],
      "notes": "补充说明(可空)"
    }
  ]
}
"""


def build_user_prompt(text: str) -> str:
    return f"请抽取以下政策文本中的公式信息，并按要求的 JSON 结构输出：\n\n{text}\n\n请仅输出 JSON 对象。"


# 用于自省/文档
SCHEMA_HINT = json.loads(
    '{"source_text":"","topic":"","formulas":[{"id":"","name":"","latex":"","description":"","variables":[{"symbol":"","name":"","unit":"","role":"","description":""}],"dependencies":[],"notes":""}]}'
)

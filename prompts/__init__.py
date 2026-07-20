"""提示词作为数据存放，与逻辑解耦。

- extract.py  : 抽取阶段的 system prompt
- codegen.py  : 代码生成阶段的 system prompt

修改提示词不影响任何业务模块；业务模块也不感知提示词的具体措辞。
"""

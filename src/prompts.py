"""
src/prompts.py
动态 Prompt 片段模块（GEN-003）。

根据 RouterQueryEngine 路由结果，为不同 doc_type 注入差异化的 Prompt 片段，
引导 LLM 以最适合该文档类型的方式组织回答。

doc_type 枚举（与 INDEX-002 保持一致）：
    trend       → 01_AI趋势总览.md（AI技术趋势）
    career      → 02_PM转型路径.md（产品经理转型）
    methodology → 03_AI产品设计方法论.md（设计方法论）
    skills      → 04_技能学习路径.md（技能学习）
    interview   → 05_面试准备.md（面试准备）

使用方式：
    from src.prompts import get_prompt_for_doc_type
    prompt_fragment = get_prompt_for_doc_type('interview')
"""

from typing import Optional

# ── 各 doc_type 对应的 Prompt 片段 ──────────────────────────────────────────
# 每个片段都是对 LLM 的补充指令，追加在系统提示词之后，引导回答风格

_PROMPT_FRAGMENTS: dict[str, str] = {
    "interview": """
## 面试回答指导原则

当回答面试相关问题时，请遵循以下结构化框架：

1. **回答框架**：使用 STAR 法则（情境-任务-行动-结果）或 PREP 法则（观点-原因-例子-重申）组织回答
2. **核心要点**：先给出 1-2 句核心观点，再展开说明
3. **具体示例**：结合知识库中的具体案例或数据支撑观点
4. **加分项提示**：在回答末尾指出该问题的加分项或常见误区

回答应简洁有力，面试官友好，避免过于学术化的表达。
""",

    "trend": """
## AI趋势分析指导原则

当回答AI技术趋势相关问题时，请遵循以下原则：

1. **数据引用**：优先引用知识库中的具体数据、统计数字或研究结论
2. **时间维度**：明确区分当前现状、近期趋势（1-2年）和长期展望（3-5年）
3. **影响分析**：分析趋势对产品经理工作的具体影响
4. **对比视角**：在适当时候对比不同技术路线的优劣（如 RAG vs Fine-tuning）

回答应客观、有据可查，避免过度乐观或悲观的预测。
""",

    "methodology": """
## 方法论讲解指导原则

当回答AI产品设计方法论相关问题时，请遵循以下原则：

1. **步骤拆解**：将方法论分解为清晰的步骤或阶段，每步配以具体操作说明
2. **实操导向**：给出可直接落地的工具、模板或检查清单
3. **场景举例**：结合具体产品场景说明方法论的应用
4. **注意事项**：指出常见误区和需要特别注意的关键点

回答应结构清晰，可操作性强，避免空泛的理论描述。
""",

    "skills": """
## 技能学习路径指导原则

当回答技能学习相关问题时，请遵循以下原则：

1. **路径规划**：给出从入门到进阶的清晰学习路径，标注每个阶段的目标
2. **资源推荐**：优先推荐知识库中提到的具体书籍、课程或工具
3. **时间估算**：给出每个学习阶段的大致时间投入建议
4. **优先级排序**：明确哪些技能是必须掌握的，哪些是加分项

回答应务实，考虑学习者的时间成本，避免推荐过多资源造成选择困难。
""",

    "career": """
## 职业转型指导原则

当回答产品经理转型相关问题时，请遵循以下原则：

1. **阶段划分**：明确转型的不同阶段（认知期、学习期、实践期、成熟期）
2. **行动建议**：给出每个阶段具体可执行的行动项
3. **风险提示**：指出转型过程中常见的陷阱和误区
4. **成功标志**：描述每个阶段完成的标志性成果

回答应鼓励性但务实，结合知识库中的具体转型路径案例。
""",
}

# 默认 Prompt 片段（当 doc_type 未知或不在枚举中时使用）
_DEFAULT_PROMPT = """
## 回答指导原则

请基于知识库内容，给出准确、结构清晰、实用的回答。
如果问题超出知识库范围，请诚实告知。
"""


def get_prompt_for_doc_type(doc_type: Optional[str]) -> str:
    """
    根据 doc_type 返回对应的 Prompt 片段。

    Args:
        doc_type: 文档类型枚举值（trend/career/methodology/skills/interview）
                  传入 None 或未知值时返回默认 Prompt

    Returns:
        str: 对应的 Prompt 片段字符串

    Examples:
        >>> p = get_prompt_for_doc_type('interview')
        >>> '框架' in p
        True
        >>> p = get_prompt_for_doc_type('trend')
        >>> '数据引用' in p
        True
    """
    if doc_type is None:
        return _DEFAULT_PROMPT
    return _PROMPT_FRAGMENTS.get(doc_type, _DEFAULT_PROMPT)


def get_all_doc_types() -> list[str]:
    """返回所有支持的 doc_type 枚举值列表"""
    return list(_PROMPT_FRAGMENTS.keys())

"""
src/intent.py
意图分类器模块 — Phase 8 意图路由

职责：
    判断用户消息是否需要查询专业知识库，将消息分为两类：
    - KNOWLEDGE：专业问题、边界模糊问题、默认（保守策略）
    - CHITCHAT：明确的寒暄、打招呼、与领域完全无关的问题

设计原则（来自 docs/intent-routing-design.md）：
    - 保守策略：误判代价不对称，宁可多走一次检索，也不漏掉专业内容
    - 边界模糊一律走 KNOWLEDGE
    - 调用失败时降级为 KNOWLEDGE，保证主流程不中断

使用方式：
    from src.intent import classify_intent
    intent = await classify_intent(message, llm)  # "KNOWLEDGE" or "CHITCHAT"
"""

import logging
from typing import Literal

logger = logging.getLogger(__name__)

# 意图分类 Prompt（来自设计文档 §3.1）
_CLASSIFY_PROMPT_TEMPLATE = """你是一个意图分类器。判断用户消息是否需要查询专业知识库。

知识库内容范围：AI技术趋势、产品经理转型、AI产品设计方法论、技能学习路径、面试准备。

规则：
- 只有明确是【闲聊/寒暄/与上述领域完全无关】时，才回答 CHITCHAT
- 其他所有情况（包括不确定的），一律回答 KNOWLEDGE
- 只输出一个单词：KNOWLEDGE 或 CHITCHAT，不要有任何其他内容

用户消息：{message}"""


async def classify_intent(
    message: str,
    llm,
    fallback: Literal["KNOWLEDGE", "CHITCHAT"] = "KNOWLEDGE",
) -> Literal["KNOWLEDGE", "CHITCHAT"]:
    """
    异步意图分类：判断用户消息是否需要查询知识库。

    Args:
        message:  用户输入的原始消息
        llm:      LlamaIndex LLM 实例（需支持 acomplete 方法）
        fallback: 调用失败时的降级返回值，默认 "KNOWLEDGE"

    Returns:
        "KNOWLEDGE" 或 "CHITCHAT"

    Notes:
        - 任何异常（超时、网络、解析错误）均静默降级为 fallback，不向上抛出
        - 响应解析容错：取返回内容第一个单词，大小写不敏感
        - 匹配失败时降级为 fallback
    """
    prompt = _CLASSIFY_PROMPT_TEMPLATE.format(message=message)

    try:
        response = await llm.acomplete(prompt)
        raw_text: str = response.text.strip()

        # 容错解析：取第一个单词，大小写不敏感
        first_word = raw_text.split()[0].upper() if raw_text.split() else ""

        if first_word == "CHITCHAT":
            logger.debug(f"[IntentClassifier] '{message[:30]}...' → CHITCHAT")
            return "CHITCHAT"
        elif first_word == "KNOWLEDGE":
            logger.debug(f"[IntentClassifier] '{message[:30]}...' → KNOWLEDGE")
            return "KNOWLEDGE"
        else:
            # 返回内容不符合预期，降级
            logger.warning(
                f"[IntentClassifier] 无法解析响应 '{raw_text[:50]}'，降级为 {fallback}"
            )
            return fallback

    except Exception as e:
        # 宽泛捕获：超时、网络异常、API 错误等均降级，保证主流程不中断
        logger.warning(
            f"[IntentClassifier] 调用失败（{type(e).__name__}: {e}），降级为 {fallback}"
        )
        return fallback

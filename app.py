"""
app.py — 薄入口
第二步：启动 Chainlit 对话界面，提供 RAG 问答服务
运行方式：uv run chainlit run app.py

核心逻辑已迁移至 src/engine.py，本文件只负责：
- Chainlit 事件处理（on_chat_start / on_message）
- 应用启动时加载引擎
- 多轮对话历史管理（GEN-001）：每个 session 独立维护 ChatEngine 实例
- 流式输出（GEN-002）：逐 token 输出，消除用户等待感
- 意图路由（INTENT-003）：入口分流，CHITCHAT 走直答路径，KNOWLEDGE 走检索链
"""

from pathlib import Path
import chainlit as cl
from llama_index.llms.openai_like import OpenAILike
from llama_index.core.llms import ChatMessage

from src.config import settings
from src.engine import build_chat_engine
from src.intent import classify_intent

# ── 轻量对话历史最大轮数（与 ChatMemoryBuffer token_limit=4096 对齐）──
_MAX_HISTORY_ROUNDS = 10

# 应用启动时预加载引擎（避免每次对话都重新加载）
# 注意：build_chat_engine 每次调用都会创建新实例，每个 session 独立创建
# 这里只做一次性的模型加载检查
print("⏳ 正在加载 RAG 引擎，请稍候...")
_engine_ready = False
_engine_error = None

try:
    # 预热：验证索引和模型可用（不保留实例，每个 session 独立创建）
    _test_engine = build_chat_engine()
    _engine_ready = True
    print(f"✅ RAG 引擎加载完成！LLM: {settings.LLM_MODEL} | Embedding: {settings.EMBED_MODEL}")
except EnvironmentError as e:
    _engine_error = str(e)
    print(_engine_error)
except FileNotFoundError as e:
    _engine_error = str(e)
    print(f"❌ {e}")


def _build_llm() -> OpenAILike:
    """创建用于意图分类和闲聊直答的 LLM 实例（不含 RAG 检索链）"""
    return OpenAILike(
        model=settings.LLM_MODEL,
        api_key=settings.API_KEY,
        api_base=settings.API_BASE_URL,
        max_tokens=2048,
        temperature=0.7,  # 闲聊路径适当提高温度，回复更自然
        is_chat_model=True,
        context_window=32768,
    )


@cl.on_chat_start
async def on_chat_start():
    """用户开始新对话时：初始化独立的 ChatEngine 实例并发送欢迎消息"""
    if not _engine_ready:
        await cl.Message(
            content="❌ 知识库索引未找到，请先运行：\n```\nuv run python build_index.py\n```"
        ).send()
        return

    # 为每个 session 独立创建 ChatEngine 实例（GEN-001 核心：不同用户不串话）
    try:
        chat_engine = build_chat_engine()
        cl.user_session.set("chat_engine", chat_engine)
    except Exception as e:
        await cl.Message(content=f"❌ 引擎初始化失败：{str(e)}").send()
        return

    # 创建用于意图分类和闲聊直答的 LLM 实例（INTENT-003）
    llm = _build_llm()
    cl.user_session.set("llm", llm)

    # 初始化轻量对话历史（INTENT-003 核心：跨路径上下文连贯）
    # 两条路径（KNOWLEDGE + CHITCHAT）的回答均写入此列表
    cl.user_session.set("chat_history", [])

    intent_status = "✅ 已启用" if settings.INTENT_CLASSIFY_ENABLED else "⏸️ 已关闭（所有消息走知识库）"

    welcome = f"""👋 你好！我是你的 **AI产品顾问**，专注于以下领域：

- 📊 **2026年AI技术趋势**：大模型、多模态、Agent、RAG的最新进展
- 🔄 **产品经理转型路径**：从传统PM到AI-Native PM的完整路径
- 🛠️ **AI产品设计方法论**：不确定性设计、交互框架、需求分析
- 📚 **技能学习路径**：必读书单、课程推荐、实战建议
- 💼 **面试准备**：高频题目、回答框架、加分项

> ⚙️ **当前配置**
> - 🤖 LLM 模型：`{settings.LLM_MODEL}`
> - 🔢 Embedding：`{settings.EMBED_MODEL}`
> - 📦 召回数量：TOP_K = `{settings.TOP_K}`
> - 🎯 相似度阈值：SIMILARITY_CUTOFF = `{settings.SIMILARITY_CUTOFF}`
> - 💬 对话模式：多轮对话（支持追问，最近 10 轮历史）
> - ⚡ 输出模式：流式输出（逐 token 显示）
> - 🧭 意图路由：{intent_status}

你可以问我任何关于AI时代产品经理的问题，比如：
- "AI时代哪些PM工作会被替代？"
- "RAG和Fine-tuning怎么选择？"
- "如何设计AI功能的评估体系？"
- "产品经理转型AI方向需要学什么？"

请开始提问吧！"""

    await cl.Message(content=welcome).send()


@cl.on_message
async def on_message(message: cl.Message):
    """处理用户消息（意图路由 + 多轮对话 + 流式输出，INTENT-003 + GEN-001 + GEN-002）"""
    # 从 session 中取出当前用户的引擎和历史
    chat_engine = cl.user_session.get("chat_engine")
    llm = cl.user_session.get("llm")
    chat_history: list = cl.user_session.get("chat_history") or []

    if chat_engine is None:
        await cl.Message(
            content="❌ 知识库未初始化，请先运行 build_index.py"
        ).send()
        return

    # ── 意图分类（INTENT-003 核心）────────────────────────────
    # INTENT_CLASSIFY_ENABLED=false 时跳过分类，所有消息走知识库路径
    if settings.INTENT_CLASSIFY_ENABLED and llm is not None:
        intent = await classify_intent(message.content, llm)
    else:
        intent = "KNOWLEDGE"

    # ── 路由分发 ──────────────────────────────────────────────
    msg = cl.Message(content="")
    await msg.send()

    reply_text = ""

    try:
        if intent == "CHITCHAT":
            # ── 闲聊直答路径：跳过检索，携带轻量对话历史 ──────
            reply_text = await _handle_chitchat(message.content, llm, chat_history, msg)
        else:
            # ── 知识库路径：走现有 CondensePlusContextChatEngine 检索链 ──
            reply_text = await _handle_knowledge(message.content, chat_engine, msg)

    except Exception as e:
        # 流式过程中出现异常：已输出的内容保留，末尾追加错误提示
        await msg.stream_token(f"\n\n❌ 查询出错：{str(e)}\n\n请检查 API 配置是否正确，或网络是否可用。")
        await msg.update()
        return

    # ── 写入轻量对话历史（两条路径均写入，保证跨路径上下文连贯）──
    chat_history.append({"role": "user", "content": message.content})
    chat_history.append({"role": "assistant", "content": reply_text})

    # 超过最大轮数时，从头部移除最旧的一轮（2条消息）
    while len(chat_history) > _MAX_HISTORY_ROUNDS * 2:
        chat_history.pop(0)
        chat_history.pop(0)

    cl.user_session.set("chat_history", chat_history)


async def _handle_chitchat(
    user_message: str,
    llm: OpenAILike,
    chat_history: list,
    msg: cl.Message,
) -> str:
    """
    闲聊直答路径：跳过检索，用 CHITCHAT_SYSTEM_PROMPT + 对话历史直接调用 LLM。

    Returns:
        完整的回复文本（用于写入 chat_history）
    """
    # 构建 messages：system + 历史 + 当前消息
    messages = [
        ChatMessage(role="system", content=settings.CHITCHAT_SYSTEM_PROMPT),
    ]
    for turn in chat_history:
        messages.append(ChatMessage(role=turn["role"], content=turn["content"]))
    messages.append(ChatMessage(role="user", content=user_message))

    # 流式输出
    full_reply = ""
    response = await llm.astream_chat(messages)
    async for chunk in response:
        delta = chunk.delta or ""
        if delta:
            await msg.stream_token(delta)
            full_reply += delta

    await msg.update()
    return full_reply


async def _handle_knowledge(
    user_message: str,
    chat_engine,
    msg: cl.Message,
) -> str:
    """
    知识库路径：走现有 CondensePlusContextChatEngine 检索链（逻辑完全不变）。

    Returns:
        完整的回复文本（用于写入 chat_history）
    """
    # astream_chat：异步流式多轮对话（GEN-001 + GEN-002 结合）
    streaming_response = await chat_engine.astream_chat(user_message)

    # 逐 token 流式输出
    full_reply = ""
    async for token in streaming_response.async_response_gen():
        await msg.stream_token(token)
        full_reply += token

    # 流式完成后，追加来源引用信息
    sources = []
    if hasattr(streaming_response, "source_nodes") and streaming_response.source_nodes:
        seen_files = set()
        for node in streaming_response.source_nodes:
            fname = node.metadata.get("file_name", "")
            if fname and fname not in seen_files:
                seen_files.add(fname)
                display_name = Path(fname).stem
                score = node.score if node.score else 0
                sources.append(f"📄 {display_name}（相关度：{score:.0%}）")

    if sources:
        sources_text = "\n\n---\n**📚 参考来源：**\n" + "\n".join(sources)
        await msg.stream_token(sources_text)
        full_reply += sources_text

    # 完成流式输出
    await msg.update()
    return full_reply

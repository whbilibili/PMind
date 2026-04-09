"""
app.py — 薄入口
第二步：启动 Chainlit 对话界面，提供 RAG 问答服务
运行方式：uv run chainlit run app.py

核心逻辑已迁移至 src/engine.py，本文件只负责：
- Chainlit 事件处理（on_chat_start / on_message）
- 应用启动时加载引擎
- 多轮对话历史管理（GEN-001）：每个 session 独立维护 ChatEngine 实例
"""

from pathlib import Path
import chainlit as cl

from src.config import settings
from src.engine import build_chat_engine


# 应用启动时预加载引擎（避免每次对话都重新加载）
# 注意：build_chat_engine 返回的是工厂函数，每个 session 独立创建 ChatEngine 实例
# 这里只做一次性的模型加载检查，实际 ChatEngine 在 on_chat_start 中按 session 创建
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

你可以问我任何关于AI时代产品经理的问题，比如：
- "AI时代哪些PM工作会被替代？"
- "RAG和Fine-tuning怎么选择？"
- "如何设计AI功能的评估体系？"
- "产品经理转型AI方向需要学什么？"

请开始提问吧！"""

    await cl.Message(content=welcome).send()


@cl.on_message
async def on_message(message: cl.Message):
    """处理用户消息（多轮对话模式，GEN-001）"""
    # 从 session 中取出当前用户的 ChatEngine 实例
    chat_engine = cl.user_session.get("chat_engine")

    if chat_engine is None:
        await cl.Message(
            content="❌ 知识库未初始化，请先运行 build_index.py"
        ).send()
        return

    # 显示思考中状态
    thinking_msg = cl.Message(content="⏳ 正在检索知识库并生成回答...")
    await thinking_msg.send()

    try:
        # 使用 chat() 而非 query()，支持多轮对话历史（GEN-001 核心）
        response = await cl.make_async(chat_engine.chat)(message.content)

        # 构建回答内容
        answer = str(response)

        # 提取来源信息
        sources = []
        if hasattr(response, "source_nodes") and response.source_nodes:
            seen_files = set()
            for node in response.source_nodes:
                fname = node.metadata.get("file_name", "")
                if fname and fname not in seen_files:
                    seen_files.add(fname)
                    display_name = Path(fname).stem
                    score = node.score if node.score else 0
                    sources.append(f"📄 {display_name}（相关度：{score:.0%}）")

        # 组合最终回答
        final_content = answer
        if sources:
            final_content += "\n\n---\n**📚 参考来源：**\n" + "\n".join(sources)

        # 更新消息内容
        thinking_msg.content = final_content
        await thinking_msg.update()

    except Exception as e:
        thinking_msg.content = f"❌ 查询出错：{str(e)}\n\n请检查 API 配置是否正确，或网络是否可用。"
        await thinking_msg.update()

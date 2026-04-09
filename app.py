"""
app.py
第二步：启动 Chainlit 对话界面，提供 RAG 问答服务
运行方式：uv run chainlit run app.py
"""

import os
import chromadb
import chainlit as cl
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 配置（必须在所有 import 之后、使用配置之前调用）
load_dotenv()

from llama_index.core import VectorStoreIndex, Settings
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.vector_stores.chroma import ChromaVectorStore

# ── 配置区（从 .env 读取，缺失时给出明确错误）────────────────
def _require_env(key: str) -> str:
    """读取必填环境变量，缺失时抛出明确错误而非 KeyError"""
    value = os.getenv(key)
    if not value:
        raise EnvironmentError(
            f"❌ 缺少必要的环境变量：{key}\n"
            f"   请检查项目根目录下的 .env 文件是否存在且已正确填写。\n"
            f"   参考模板：.env.example"
        )
    return value

CHROMA_DIR       = os.getenv("CHROMA_DIR", "./data/chroma")
COLLECTION_NAME  = os.getenv("COLLECTION_NAME", "pm_knowledge")
API_BASE_URL     = _require_env("API_BASE_URL")
API_KEY          = _require_env("API_KEY")
LLM_MODEL        = os.getenv("LLM_MODEL", "deepseek-v3-friday")
EMBED_MODEL      = os.getenv("EMBED_MODEL", "text-embedding-3-small")
TOP_K            = int(os.getenv("TOP_K", "6"))
MIN_SCORE        = float(os.getenv("MIN_SCORE", "0.3"))
# ────────────────────────────────────────────────────────────

# 系统提示词
SYSTEM_PROMPT = """你是一位专业的AI产品顾问，专注于帮助产品经理理解AI趋势、掌握AI产品设计方法论、规划职业转型路径。

你的回答基于提供的知识库内容。请遵循以下原则：

1. **准确性优先**：只基于知识库中的内容回答，不要编造信息
2. **结构清晰**：使用适当的标题和列表组织回答
3. **实用导向**：给出具体可操作的建议，而不是泛泛而谈
4. **诚实透明**：如果知识库中没有相关信息，直接说明，不要猜测

如果用户的问题超出知识库范围，请诚实告知，并建议用户查阅其他资料。"""


def load_query_engine():
    """加载向量索引和查询引擎"""
    if not Path(CHROMA_DIR).exists():
        raise FileNotFoundError(
            f"索引目录不存在：{CHROMA_DIR}\n"
            "请先运行：uv run python build_index.py"
        )

    # 加载 Embedding 模型（云端）
    embed_model = OpenAIEmbedding(
        model=EMBED_MODEL,
        api_key=API_KEY,
        api_base=API_BASE_URL,
        embed_batch_size=32,
    )

    # 加载 LLM（OpenAILike：专为第三方兼容接口设计，无模型名称白名单限制）
    llm = OpenAILike(
        model=LLM_MODEL,
        api_key=API_KEY,
        api_base=API_BASE_URL,
        max_tokens=2048,
        temperature=0.1,
        system_prompt=SYSTEM_PROMPT,
        is_chat_model=True,
        context_window=32768,
    )

    Settings.embed_model = embed_model
    Settings.llm = llm

    # 加载 ChromaDB
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    chroma_collection = chroma_client.get_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

    # 构建索引（从已有向量库加载，不重新向量化）
    index = VectorStoreIndex.from_vector_store(vector_store)

    # 构建查询引擎
    query_engine = index.as_query_engine(
        similarity_top_k=TOP_K,
        node_postprocessors=[
            SimilarityPostprocessor(similarity_cutoff=MIN_SCORE),
        ],
        streaming=False,
        response_mode="compact",
    )

    return query_engine


# 应用启动时加载引擎（避免每次对话都重新加载）
print("⏳ 正在加载 RAG 引擎，请稍候...")
try:
    query_engine = load_query_engine()
    print(f"✅ RAG 引擎加载完成！LLM: {LLM_MODEL} | Embedding: {EMBED_MODEL}")
except EnvironmentError as e:
    print(e)
    query_engine = None
except FileNotFoundError as e:
    print(f"❌ {e}")
    query_engine = None


@cl.on_chat_start
async def on_chat_start():
    """用户开始新对话时的欢迎消息"""
    if query_engine is None:
        await cl.Message(
            content="❌ 知识库索引未找到，请先运行：\n```\nuv run python build_index.py\n```"
        ).send()
        return

    welcome = f"""👋 你好！我是你的 **AI产品顾问**，专注于以下领域：

- 📊 **2026年AI技术趋势**：大模型、多模态、Agent、RAG的最新进展
- 🔄 **产品经理转型路径**：从传统PM到AI-Native PM的完整路径
- 🛠️ **AI产品设计方法论**：不确定性设计、交互框架、需求分析
- 📚 **技能学习路径**：必读书单、课程推荐、实战建议
- 💼 **面试准备**：高频题目、回答框架、加分项

> 🤖 当前模型：**{LLM_MODEL}**

你可以问我任何关于AI时代产品经理的问题，比如：
- "AI时代哪些PM工作会被替代？"
- "RAG和Fine-tuning怎么选择？"
- "如何设计AI功能的评估体系？"
- "产品经理转型AI方向需要学什么？"

请开始提问吧！"""

    await cl.Message(content=welcome).send()


@cl.on_message
async def on_message(message: cl.Message):
    """处理用户消息"""
    if query_engine is None:
        await cl.Message(
            content="❌ 知识库未初始化，请先运行 build_index.py"
        ).send()
        return

    # 显示思考中状态
    thinking_msg = cl.Message(content="⏳ 正在检索知识库并生成回答...")
    await thinking_msg.send()

    try:
        # 执行 RAG 查询
        response = await cl.make_async(query_engine.query)(message.content)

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

"""
src/engine.py
查询引擎加载模块：初始化 LLM、Embedding、ChromaDB，构建并返回 QueryEngine。

对外接口：
    load_query_engine() -> BaseQueryEngine   加载并返回查询引擎

ChromaDB collection 优先级（INDEX-001 之后）：
    优先使用 pm_knowledge_child（子节点，检索精度更高）
    兼容旧的 pm_knowledge collection（INFRA-002 遗留）
"""

from pathlib import Path

import chromadb
from llama_index.core import VectorStoreIndex, Settings
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.config import settings

# INDEX-001 引入的分层索引 collection 名称
_COLLECTION_CHILD = "pm_knowledge_child"


def _get_collection_name(chroma_client: chromadb.PersistentClient) -> str:
    """
    自动选择 collection：
    - 优先使用 pm_knowledge_child（INDEX-001 分层索引）
    - 降级到 settings.COLLECTION_NAME（旧索引兼容）
    """
    existing = {c.name for c in chroma_client.list_collections()}
    if _COLLECTION_CHILD in existing:
        return _COLLECTION_CHILD
    return settings.COLLECTION_NAME


def load_query_engine():
    """
    加载向量索引和查询引擎。

    Returns:
        BaseQueryEngine: 已配置好的 LlamaIndex 查询引擎实例

    Raises:
        FileNotFoundError: ChromaDB 索引目录不存在时抛出，提示先运行 build_index.py
    """
    chroma_dir = settings.CHROMA_DIR
    if not Path(chroma_dir).exists():
        raise FileNotFoundError(
            f"索引目录不存在：{chroma_dir}\n"
            "请先运行：uv run python build_index.py"
        )

    # 加载 Embedding 模型（云端）
    embed_model = OpenAIEmbedding(
        model=settings.EMBED_MODEL,
        api_key=settings.API_KEY,
        api_base=settings.API_BASE_URL,
        embed_batch_size=32,
    )

    # 加载 LLM（OpenAILike：专为第三方兼容接口设计，无模型名称白名单限制）
    llm = OpenAILike(
        model=settings.LLM_MODEL,
        api_key=settings.API_KEY,
        api_base=settings.API_BASE_URL,
        max_tokens=2048,
        temperature=0.1,
        system_prompt=settings.SYSTEM_PROMPT,
        is_chat_model=True,
        context_window=32768,
    )

    Settings.embed_model = embed_model
    Settings.llm = llm

    # 加载 ChromaDB（优先使用子节点 collection）
    chroma_client = chromadb.PersistentClient(path=chroma_dir)
    collection_name = _get_collection_name(chroma_client)
    print(f"   📦 使用 collection：{collection_name}")
    chroma_collection = chroma_client.get_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

    # 构建索引（从已有向量库加载，不重新向量化）
    index = VectorStoreIndex.from_vector_store(vector_store)

    # 构建查询引擎
    query_engine = index.as_query_engine(
        similarity_top_k=settings.TOP_K,
        node_postprocessors=[
            SimilarityPostprocessor(similarity_cutoff=settings.SIMILARITY_CUTOFF),
        ],
        streaming=False,
        response_mode="compact",
    )

    return query_engine

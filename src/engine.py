"""
src/engine.py
查询引擎加载模块：初始化 LLM、Embedding、ChromaDB，构建并返回 QueryEngine。

对外接口：
    load_query_engine() -> BaseQueryEngine   加载并返回混合检索查询引擎

混合检索架构（RETRIEVAL-001）：
    向量检索（VectorIndexRetriever）召回 TOP_K*2 个候选
    BM25 关键词检索（BM25Retriever）召回 TOP_K*2 个候选
    QueryFusionRetriever 以 RRF（Reciprocal Rank Fusion）算法融合两路结果，返回 TOP_K 个
    注意：RRF 分数范围约 [0, 0.016]，不是相似度分数，不使用 SimilarityPostprocessor

ChromaDB collection 优先级（INDEX-001 之后）：
    优先使用 pm_knowledge_child（子节点，检索精度更高）
    兼容旧的 pm_knowledge collection（INFRA-002 遗留）
"""

import logging
from pathlib import Path
from typing import List

import chromadb
from llama_index.core import VectorStoreIndex, Settings
from llama_index.core.retrievers import VectorIndexRetriever, QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.schema import BaseNode
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.config import settings

logger = logging.getLogger(__name__)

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


def _load_all_nodes_from_chroma(
    chroma_client: chromadb.PersistentClient,
    collection_name: str,
) -> List[BaseNode]:
    """
    从 ChromaDB collection 中加载所有节点的文本，用于构建 BM25 索引。
    BM25 是内存索引，每次启动时从向量库重建，耗时 < 1 秒（决策 4）。

    Args:
        chroma_client: ChromaDB 客户端
        collection_name: collection 名称

    Returns:
        包含所有节点文本的 TextNode 列表
    """
    from llama_index.core.schema import TextNode

    collection = chroma_client.get_collection(collection_name)
    total = collection.count()
    if total == 0:
        return []

    # 分批加载，避免一次性加载过多数据
    batch_size = 500
    all_nodes: List[BaseNode] = []
    offset = 0

    while offset < total:
        results = collection.get(
            limit=batch_size,
            offset=offset,
            include=["documents", "metadatas"],
        )
        for doc_text, metadata, node_id in zip(
            results["documents"],
            results["metadatas"],
            results["ids"],
        ):
            node = TextNode(
                text=doc_text or "",
                id_=node_id,
                metadata=metadata or {},
            )
            all_nodes.append(node)
        offset += batch_size

    return all_nodes


def load_query_engine():
    """
    加载混合检索查询引擎（RETRIEVAL-001）。

    检索流程：
        1. VectorIndexRetriever 向量检索，召回 TOP_K*2 个候选
        2. BM25Retriever 关键词检索，召回 TOP_K*2 个候选（内存索引，从 ChromaDB 重建）
        3. QueryFusionRetriever 以 RRF 算法融合两路结果，num_queries=1（不生成扩展查询）
        4. 最终返回 TOP_K 个节点（RRF 分数不是相似度分数，不使用 SimilarityPostprocessor）

    Returns:
        RetrieverQueryEngine: 已配置好的混合检索查询引擎实例

    Raises:
        FileNotFoundError: ChromaDB 索引目录不存在时抛出，提示先运行 build_index.py
    """
    chroma_dir = settings.CHROMA_DIR
    if not Path(chroma_dir).exists():
        raise FileNotFoundError(
            f"索引目录不存在：{chroma_dir}\n"
            "请先运行：uv run python build_index.py"
        )

    # ── 1. 初始化模型 ────────────────────────────────────────
    embed_model = OpenAIEmbedding(
        model=settings.EMBED_MODEL,
        api_key=settings.API_KEY,
        api_base=settings.API_BASE_URL,
        embed_batch_size=32,
    )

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

    # ── 2. 加载 ChromaDB ─────────────────────────────────────
    chroma_client = chromadb.PersistentClient(path=chroma_dir)
    collection_name = _get_collection_name(chroma_client)
    print(f"   📦 使用 collection：{collection_name}")

    chroma_collection = chroma_client.get_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    index = VectorStoreIndex.from_vector_store(vector_store)

    # ── 3. 构建向量检索器（召回 TOP_K*2 个候选）────────────────
    candidate_k = settings.TOP_K * 2
    vector_retriever = VectorIndexRetriever(
        index=index,
        similarity_top_k=candidate_k,
    )
    print(f"   🔍 向量检索器：similarity_top_k={candidate_k}")

    # ── 4. 构建 BM25 检索器（从 ChromaDB 加载节点文本重建索引）──
    print(f"   📚 加载节点文本，构建 BM25 索引...")
    all_nodes = _load_all_nodes_from_chroma(chroma_client, collection_name)
    bm25_retriever = BM25Retriever.from_defaults(
        nodes=all_nodes,
        similarity_top_k=candidate_k,
        language="zh",          # 中文分词
        verbose=False,
    )
    print(f"   🔍 BM25 检索器：节点数={len(all_nodes)}，similarity_top_k={candidate_k}")

    # ── 5. QueryFusionRetriever（RRF 融合）──────────────────────
    # num_queries=1：不生成扩展查询，只融合两路检索结果
    # use_async=False：同步模式，与 Chainlit 的 asyncio 事件循环兼容
    # llm=llm：显式传入，避免 QueryFusionRetriever 尝试初始化默认 OpenAI LLM
    # 注意：RRF 分数范围约 [0, 0.016]，不是相似度分数，不使用 SimilarityPostprocessor
    print(f"   📊 检索统计：vector_hits≤{candidate_k}，bm25_hits≤{candidate_k}（运行时实际数量见 verbose 日志）")
    fusion_retriever = QueryFusionRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        llm=llm,
        similarity_top_k=settings.TOP_K,
        num_queries=1,
        mode=FUSION_MODES.RECIPROCAL_RANK,
        use_async=False,
        verbose=True,
    )
    print(f"   🔀 融合检索器：RRF 模式，最终返回 top_k={settings.TOP_K}")

    # ── 6. 构建查询引擎 ──────────────────────────────────────
    # RRF 分数不是相似度分数（范围约 0~0.016），不使用 SimilarityPostprocessor
    query_engine = RetrieverQueryEngine.from_args(
        retriever=fusion_retriever,
        node_postprocessors=[],
        streaming=False,
        response_mode="compact",
    )

    return query_engine

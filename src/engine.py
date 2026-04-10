"""
src/engine.py
查询引擎加载模块：初始化 LLM、Embedding、ChromaDB，构建并返回 QueryEngine。

对外接口：
    load_query_engine(use_hyde) -> BaseQueryEngine   加载并返回混合检索 + AutoMerging 查询引擎
    load_router_engine() -> RouterQueryEngine  加载并返回基于 doc_type 路由的查询引擎
    build_chat_engine(use_hyde) -> CondensePlusContextChatEngine  加载并返回多轮对话引擎（GEN-001）
    get_prompt_for_doc_type(doc_type) -> str  返回指定 doc_type 的 Prompt 片段（GEN-003，代理到 src.prompts）

检索架构（RETRIEVAL-001 + RETRIEVAL-002 + POSTRET-001 + POSTRET-002）：
    1. 混合检索（子节点层）：
       - VectorIndexRetriever 向量检索，召回 TOP_K*3 个子节点候选
       - BM25Retriever 关键词检索，召回 TOP_K*3 个子节点候选
       - QueryFusionRetriever 以 RRF 算法融合两路结果
    2. AutoMerging（父节点层）：
       - 对融合后的子节点，按 parent_id 分组
       - 若某父节点下命中子节点比例 > simple_ratio_thresh（默认 0.4），则合并为父节点
       - 最终返回父节点（1024 token 级别），提供完整上下文
    3. BGE Reranker（精排层）：
       - FlagEmbeddingReranker（BAAI/bge-reranker-base）对父节点重新打分
       - 精选出 TOP_K 个，分数范围 [0,1] 降序排列
    4. LongContextReorder（重排层，POSTRET-002）：
       - 将 Reranker 排序后的节点重新排列，缓解 Lost-in-the-Middle 问题
       - 最高分和最低分节点放到上下文首尾，中等分数节点放中间
    5. 父节点通过 SimpleDocumentStore 提供（从 ChromaDB parent collection 重建）

ChromaDB collection：
    pm_knowledge_child   — 子节点（chunk_size=256），供检索阶段使用
    pm_knowledge_parent  — 父节点（chunk_size=1024），供合并阶段使用

注意（决策 8）：
    RRF 分数范围约 [0, 0.016]，不是相似度分数，不使用 SimilarityPostprocessor
"""

import json
import logging
from pathlib import Path
from typing import List

import chromadb
from llama_index.core import VectorStoreIndex, Settings, StorageContext
from llama_index.core.chat_engine import CondensePlusContextChatEngine
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.postprocessor import LongContextReorder
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.retrievers import AutoMergingRetriever, QueryFusionRetriever
from pydantic import ConfigDict, PrivateAttr
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.core.query_engine import RetrieverQueryEngine, RouterQueryEngine, TransformQueryEngine
from llama_index.core.indices.query.query_transform.base import HyDEQueryTransform
from llama_index.core.schema import BaseNode, TextNode
from llama_index.core.selectors import LLMSingleSelector, LLMMultiSelector
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.config import settings
from src.prompts import get_prompt_for_doc_type  # noqa: F401  GEN-003：对外暴露，供外部直接从 src.engine 导入

logger = logging.getLogger(__name__)

# ChromaDB collection 名称
_COLLECTION_CHILD = "pm_knowledge_child"
_COLLECTION_PARENT = "pm_knowledge_parent"
_COLLECTION_LEGACY = "pm_knowledge"  # INFRA-002 遗留，兼容用


def _get_collection_name(chroma_client: chromadb.PersistentClient) -> str:
    """
    自动选择子节点 collection：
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
    """
    collection = chroma_client.get_collection(collection_name)
    total = collection.count()
    if total == 0:
        return []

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


def _build_parent_docstore(
    chroma_client: chromadb.PersistentClient,
) -> SimpleDocumentStore:
    """
    从 ChromaDB pm_knowledge_parent collection 加载所有父节点，
    重建为带有 child_nodes 关系的 TextNode，存入 SimpleDocumentStore。

    父节点的完整序列化数据（含 child_nodes 关系）存储在 metadata['_node_content'] 中，
    由 LlamaIndex VectorStoreIndex 在写入时自动序列化。

    Returns:
        SimpleDocumentStore：包含所有父节点，供 AutoMergingRetriever 合并时查找
    """
    existing = {c.name for c in chroma_client.list_collections()}
    if _COLLECTION_PARENT not in existing:
        logger.warning(f"父节点 collection '{_COLLECTION_PARENT}' 不存在，AutoMerging 将降级为子节点模式")
        return SimpleDocumentStore()

    parent_col = chroma_client.get_collection(_COLLECTION_PARENT)
    total = parent_col.count()
    if total == 0:
        return SimpleDocumentStore()

    docstore = SimpleDocumentStore()
    batch_size = 500
    offset = 0
    loaded = 0

    while offset < total:
        results = parent_col.get(
            limit=batch_size,
            offset=offset,
            include=["documents", "metadatas"],
        )
        for doc_text, metadata, node_id in zip(
            results["documents"],
            results["metadatas"],
            results["ids"],
        ):
            # 优先从 _node_content 重建完整节点（含 child_nodes 关系）
            node_content_str = metadata.get("_node_content", "")
            if node_content_str:
                try:
                    node_dict = json.loads(node_content_str)
                    node = TextNode.from_dict(node_dict)
                    docstore.add_documents([node])
                    loaded += 1
                    continue
                except Exception as e:
                    logger.debug(f"从 _node_content 重建节点失败（{node_id}）: {e}")

            # 降级：直接用文本构建 TextNode（无 child_nodes 关系，AutoMerging 不会合并）
            node = TextNode(
                text=doc_text or "",
                id_=node_id,
                metadata={k: v for k, v in metadata.items() if not k.startswith("_")},
            )
            docstore.add_documents([node])
            loaded += 1

        offset += batch_size

    logger.info(f"父节点 docstore 构建完成：{loaded} 个父节点")
    return docstore


def load_query_engine(use_hyde: bool = True):
    """
    加载混合检索 + AutoMerging 查询引擎（RETRIEVAL-001 + RETRIEVAL-002 + QUERY-001）。

    检索流程：
        1. [可选] HyDE 查询变换：用 LLM 生成假设答案，用假设答案向量替代原始问题向量检索
        2. 混合检索（子节点）：VectorIndexRetriever + BM25Retriever → RRF 融合
        3. AutoMerging：将命中子节点比例高的父节点合并为完整上下文
        4. 最终 source_nodes 返回父节点（1024 token），metadata 含 merged_from_children

    Args:
        use_hyde: 是否启用 HyDE 查询变换，默认 True。
                  对短问题（< 10 字）效果显著，对长问题影响较小。
                  HyDE 生成的假设答案仅记录在 debug 日志中，不展示给用户。

    Returns:
        RetrieverQueryEngine 或 TransformQueryEngine: 已配置好的查询引擎实例

    Raises:
        FileNotFoundError: ChromaDB 索引目录不存在时抛出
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
    child_collection_name = _get_collection_name(chroma_client)
    print(f"   📦 子节点 collection：{child_collection_name}")

    chroma_collection = chroma_client.get_collection(child_collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    index = VectorStoreIndex.from_vector_store(vector_store)

    # ── 3. 构建混合检索器（子节点层，RETRIEVAL-001）──────────────
    # POSTRET-001：候选数从 TOP_K*2 扩大到 TOP_K*3，为 Reranker 提供更多候选
    candidate_k = settings.TOP_K * 3
    vector_retriever = index.as_retriever(similarity_top_k=candidate_k)

    print(f"   📚 加载子节点文本，构建 BM25 索引...")
    all_child_nodes = _load_all_nodes_from_chroma(chroma_client, child_collection_name)
    bm25_retriever = BM25Retriever.from_defaults(
        nodes=all_child_nodes,
        similarity_top_k=candidate_k,
        language="zh",
        verbose=False,
    )
    print(f"   🔍 混合检索器：vector+BM25 各召回 {candidate_k} 个子节点候选（TOP_K*3，供 Reranker 精选）")

    # RRF 融合（num_queries=1：不生成扩展查询，只融合两路结果）
    fusion_retriever = QueryFusionRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        llm=llm,
        similarity_top_k=candidate_k,   # 融合后保留更多候选，供 AutoMerging 判断合并比例
        num_queries=1,
        mode=FUSION_MODES.RECIPROCAL_RANK,
        use_async=False,
        verbose=False,
    )

    # ── 4. 构建父节点 docstore（RETRIEVAL-002）──────────────────
    print(f"   🗂️  加载父节点，构建 docstore...")
    parent_docstore = _build_parent_docstore(chroma_client)
    parent_count = len(list(parent_docstore.docs.values()))
    print(f"   ✅ 父节点 docstore：{parent_count} 个父节点")

    # ── 5. 构建 AutoMergingRetriever ─────────────────────────
    # storage_context 只需要 docstore（父节点查找），不需要 vector_store
    storage_ctx = StorageContext.from_defaults(docstore=parent_docstore)

    # AutoMergingRetriever 接受任何有 .retrieve() 方法的检索器
    # simple_ratio_thresh=0.4：当父节点下 40% 以上子节点命中时，合并为父节点
    # （降低阈值以提高合并概率，因为 TOP_K*2 候选中每个父节点平均有 4-5 个子节点）
    auto_merging_retriever = AutoMergingRetriever(
        vector_retriever=fusion_retriever,  # 传入混合检索器（鸭子类型）
        storage_context=storage_ctx,
        simple_ratio_thresh=0.4,
        verbose=True,
    )
    print(f"   🔀 AutoMergingRetriever：ratio_thresh=0.4，最终返回 top_k={settings.TOP_K}")

    # ── 6. 构建 BGE Reranker（POSTRET-001）──────────────────────
    # 流程：AutoMerging 召回父节点 → Reranker 精选 TOP_K 个 → _ChildToParentPromoter 兜底
    # 使用 sentence-transformers CrossEncoder 加载 BAAI/bge-reranker-base
    # （FlagEmbedding 库在 Python 3.13 + transformers 5.x 下有兼容问题，见决策 13）
    reranker = _BGEReranker(
        model_name="BAAI/bge-reranker-base",
        top_n=settings.TOP_K,
    )
    print(f"   🏆 BGE Reranker：BAAI/bge-reranker-base（CrossEncoder），精选 top_n={settings.TOP_K}")

    # ── 7. 构建父节点提升后处理器 ────────────────────────────
    # 将 AutoMerging 后仍残留的子节点提升为父节点，确保 source_nodes 全为父节点
    # 同时注入 merged_from_children 字段（acceptance criteria 要求）
    # 注意：Reranker 已截取 TOP_K 个，_ChildToParentPromoter 的 top_k 设为更大值避免二次截断
    parent_promoter = _ChildToParentPromoter(
        parent_docstore=parent_docstore,
        top_k=settings.TOP_K * 2,  # 宽松截断，实际由 Reranker 控制数量
    )

    # ── 7.5. 构建 LongContextReorder（POSTRET-002）──────────────
    # 缓解 Lost-in-the-Middle 问题：将 Reranker 精选后的节点重新排列
    # 最高分和最低分节点放到上下文首尾，中等分数节点放中间
    # 顺序：_BGEReranker → LongContextReorder → _ChildToParentPromoter
    long_context_reorder = LongContextReorder()
    print(f"   🔄 LongContextReorder：已启用（缓解 Lost-in-the-Middle 问题）")

    # ── 8. 构建基础查询引擎 ──────────────────────────────────
    # node_postprocessors 执行顺序：_BGEReranker → LongContextReorder → _ChildToParentPromoter
    # Reranker 先对父节点打分精选，LongContextReorder 重排缓解 Lost-in-the-Middle，
    # Promoter 再做兜底（将残留子节点提升为父节点）
    base_query_engine = RetrieverQueryEngine.from_args(
        retriever=auto_merging_retriever,
        node_postprocessors=[reranker, long_context_reorder, parent_promoter],
        streaming=False,
        response_mode="compact",
    )

    # ── 8. [可选] HyDE 查询变换包装（QUERY-001）─────────────────
    if not use_hyde:
        print(f"   ⚡ HyDE：已禁用（直接使用原始问题向量检索）")
        return base_query_engine

    # HyDEQueryTransform：用 LLM 生成假设答案，用假设答案的向量替代原始问题向量
    # include_original=True：同时保留原始问题向量，与假设答案向量融合（提高鲁棒性）
    hyde_transform = HyDEQueryTransform(
        llm=llm,
        include_original=True,
    )

    # TransformQueryEngine：在查询前先应用 HyDE 变换
    # 假设答案通过 logger.debug 记录，不展示给用户（acceptance criteria 要求）
    hyde_query_engine = _HyDEQueryEngineWrapper(
        base_engine=base_query_engine,
        hyde_transform=hyde_transform,
    )
    print(f"   🧠 HyDE：已启用（LLM 生成假设答案 → 向量检索）")
    return hyde_query_engine


def load_router_engine(selector_mode: str = "multi") -> RouterQueryEngine:
    """
    加载基于 doc_type 路由的 RouterQueryEngine（RETRIEVAL-003）。

    路由逻辑：
        - LLM 根据用户问题语义，从 5 个子引擎（trend/career/methodology/skills/interview）
          中选择最匹配的一个或多个子引擎
        - selector_mode="multi"：允许同时路由到多个子引擎并合并结果（处理跨主题问题）
        - selector_mode="single"：只路由到最匹配的单个子引擎（更精准但覆盖面窄）
        - 路由决策结果记录在 response.metadata['selected_tool'] 中

    Args:
        selector_mode: "multi"（默认，推荐）或 "single"

    Returns:
        RouterQueryEngine: 已配置好的路由查询引擎

    Raises:
        FileNotFoundError: ChromaDB 索引目录不存在时抛出
    """
    from src.router_config import build_per_doctype_engines, build_query_engine_tools

    chroma_dir = settings.CHROMA_DIR
    if not Path(chroma_dir).exists():
        raise FileNotFoundError(
            f"索引目录不存在：{chroma_dir}\n"
            "请先运行：uv run python build_index.py"
        )

    # ── 1. 初始化模型（与 load_query_engine 相同）────────────────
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

    # ── 2. 加载子节点 ChromaDB collection ───────────────────────
    chroma_client = chromadb.PersistentClient(path=chroma_dir)
    child_collection_name = _get_collection_name(chroma_client)
    print(f"   📦 子节点 collection：{child_collection_name}")

    chroma_collection = chroma_client.get_collection(child_collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    index = VectorStoreIndex.from_vector_store(vector_store)

    # ── 3. 为每个 doc_type 构建独立子引擎 ───────────────────────
    print(f"   🗂️  构建 5 个 doc_type 子引擎（trend/career/methodology/skills/interview）...")
    per_doctype_engines = build_per_doctype_engines(
        index=index,
        llm=llm,
        top_k=settings.TOP_K,
    )
    tools = build_query_engine_tools(per_doctype_engines)
    print(f"   ✅ 子引擎构建完成：{[t.metadata.name for t in tools]}")

    # ── 4. 构建路由选择器 ────────────────────────────────────────
    # selector_mode="multi"：允许同时路由到多个子引擎（处理跨主题问题，见已知卡点 2）
    # selector_mode="single"：只路由到最匹配的单个子引擎
    if selector_mode == "multi":
        selector = LLMMultiSelector.from_defaults(llm=llm)
        print(f"   🔀 路由模式：multi（允许跨主题路由）")
    else:
        selector = LLMSingleSelector.from_defaults(llm=llm)
        print(f"   🔀 路由模式：single（精准单引擎路由）")

    # ── 5. 构建 RouterQueryEngine ────────────────────────────────
    router_engine = RouterQueryEngine(
        selector=selector,
        query_engine_tools=tools,
        llm=llm,
        verbose=True,
    )

    return _RouterEngineWithMetadata(router_engine, tools)


class _RouterEngineWithMetadata:
    """
    RouterQueryEngine 的包装器，在 response.metadata 中注入 selected_tool 字段。

    RouterQueryEngine 原生不在 response.metadata 中记录路由决策，
    此包装器通过解析 verbose 输出或 source_nodes 的 metadata 来推断路由结果，
    并注入到 response.metadata['selected_tool'] 中，便于调试。
    """

    def __init__(self, engine: RouterQueryEngine, tools: list):
        self._engine = engine
        self._tool_name_map = {t.metadata.name: t for t in tools}

    def query(self, query_str: str):
        response = self._engine.query(query_str)

        # 从 source_nodes 的 metadata 推断路由到了哪个 doc_type
        selected_tools = set()
        if hasattr(response, "source_nodes") and response.source_nodes:
            for node_with_score in response.source_nodes:
                doc_type = node_with_score.node.metadata.get("doc_type", "unknown")
                if doc_type != "unknown":
                    selected_tools.add(doc_type)

        # 注入 selected_tool 到 metadata
        if not hasattr(response, "metadata") or response.metadata is None:
            response.metadata = {}
        response.metadata["selected_tool"] = list(selected_tools) if selected_tools else ["unknown"]

        logger.info(f"路由决策结果：{response.metadata['selected_tool']}")
        return response

    # 代理其他属性访问到底层引擎
    def __getattr__(self, name):
        return getattr(self._engine, name)


class _BGEReranker(BaseNodePostprocessor):
    """
    BGE Reranker 后处理器（POSTRET-001）。

    使用 sentence-transformers CrossEncoder 加载 BAAI/bge-reranker-base，
    对检索到的节点重新打分并精选 top_n 个，分数范围 [0,1] 降序排列。

    选用 CrossEncoder 而非 FlagEmbeddingReranker 的原因（决策 13）：
    FlagEmbedding 库在 Python 3.13 + transformers 5.x 环境下存在多个兼容性问题：
    - 1.3.x：依赖已移除的 transformers.utils.import_utils.is_torch_fx_available
    - 1.2.x：Python 3.13 下 Optional 未导入的 NameError
    CrossEncoder 随 llama-index-embeddings-huggingface 已安装，无额外依赖。

    模型首次运行自动从 HuggingFace 下载（约 1.1GB），缓存在 ~/.cache/huggingface/。

    修复说明（POSTRET-003 / ISS-20260409-RNK）：
    llama-index-core 0.14.20 在 BaseNodePostprocessor 中新增了异步接口
    apostprocess_nodes / _apostprocess_nodes，框架在异步查询路径下会调用这两个方法。
    原实现采用鸭子类型，缺失上述接口导致 AttributeError。
    现改为继承 BaseNodePostprocessor，父类自动提供所有同步/异步入口。
    """

    # Pydantic v2 配置：允许 CrossEncoder 等非 Pydantic 类型作为私有属性
    model_config = ConfigDict(arbitrary_types_allowed=True)

    # 私有属性：不参与 Pydantic 字段校验，在 __init__ 中手动赋值
    _model: object = PrivateAttr()
    _top_n: int = PrivateAttr()

    def __init__(self, model_name: str = "BAAI/bge-reranker-base", top_n: int = 6, **kwargs):
        # 必须先调用父类 __init__（BaseNodePostprocessor 是 Pydantic BaseModel）
        super().__init__(**kwargs)
        from sentence_transformers import CrossEncoder
        self._model = CrossEncoder(model_name)
        self._top_n = top_n
        logger.info(f"BGE Reranker 加载完成：{model_name}")

    def _postprocess_nodes(self, nodes, query_bundle=None):
        """实现 BaseNodePostprocessor 的抽象方法。父类的 postprocess_nodes /
        apostprocess_nodes / _apostprocess_nodes 均通过此方法驱动。"""
        from llama_index.core.schema import NodeWithScore

        if not nodes:
            return nodes

        # 提取查询文本
        query_str = ""
        if query_bundle is not None:
            query_str = query_bundle.query_str

        # 构建 (query, passage) 对，用 CrossEncoder 打分
        pairs = [(query_str, node.node.get_content()) for node in nodes]
        scores = self._model.predict(pairs)

        # 将 reranker 分数注入节点，并记录 debug 日志
        import math
        scored_nodes = []
        for node, score in zip(nodes, scores):
            # CrossEncoder 输出 logit，转换为 sigmoid 概率 [0,1]
            prob = 1.0 / (1.0 + math.exp(-float(score)))
            new_node = NodeWithScore(node=node.node, score=prob)
            logger.debug(f"[Reranker] node={node.node.node_id[:8]}... score={prob:.4f}")
            scored_nodes.append(new_node)

        # 按分数降序排列，截取 top_n
        scored_nodes.sort(key=lambda x: x.score or 0.0, reverse=True)
        return scored_nodes[: self._top_n]


class _HyDEQueryEngineWrapper:
    """
    HyDE 查询引擎包装器（QUERY-001）。

    职责：
    1. 接收原始用户问题
    2. 用 HyDEQueryTransform 生成假设答案，并将假设答案记录到 debug 日志
    3. 用假设答案的向量（而非原始问题向量）驱动底层检索引擎
    4. 返回底层引擎的完整 response（含 source_nodes、metadata 等）

    注意：假设答案仅记录在 debug 日志中，不展示给用户（acceptance criteria 要求）。
    """

    def __init__(self, base_engine, hyde_transform: HyDEQueryTransform):
        self._base_engine = base_engine
        self._hyde_transform = hyde_transform

    def query(self, query_str: str):
        from llama_index.core.schema import QueryBundle

        # 1. 构建原始 QueryBundle
        query_bundle = QueryBundle(query_str=query_str)

        # 2. 应用 HyDE 变换：LLM 生成假设答案，返回新的 QueryBundle
        #    新 QueryBundle 的 embedding_strs 包含假设答案文本（用于向量化）
        transformed_bundle = self._hyde_transform(query_bundle)

        # 3. 将假设答案记录到 debug 日志（不展示给用户）
        if transformed_bundle.embedding_strs:
            for i, hyp_doc in enumerate(transformed_bundle.embedding_strs):
                logger.debug(f"[HyDE] 假设答案 #{i+1}：{hyp_doc[:200]}...")

        # 4. 用变换后的 QueryBundle 驱动底层引擎检索
        response = self._base_engine.query(transformed_bundle)
        return response

    # 代理其他属性访问到底层引擎
    def __getattr__(self, name):
        return getattr(self._base_engine, name)


class _ChildToParentPromoter(BaseNodePostprocessor):
    """
    后处理器：将 AutoMerging 后仍残留的子节点提升为父节点。

    职责：
    1. 对每个子节点，查找其父节点（通过 metadata['parent_id']）
    2. 将子节点替换为父节点，并在父节点 metadata 中注入 merged_from_children 字段
    3. 去重（多个子节点可能指向同一父节点）
    4. 按分数降序排列，截取 top_k 个

    修复说明（POSTRET-003 / ISS-20260409-RNK）：
    与 _BGEReranker 同理，改为继承 BaseNodePostprocessor，
    父类自动提供 apostprocess_nodes / _apostprocess_nodes 异步接口。
    """

    # Pydantic v2 配置：允许 SimpleDocumentStore 等非 Pydantic 类型作为私有属性
    model_config = ConfigDict(arbitrary_types_allowed=True)

    # 私有属性：不参与 Pydantic 字段校验，在 __init__ 中手动赋值
    _docstore: object = PrivateAttr()
    _top_k: int = PrivateAttr()

    def __init__(self, parent_docstore: SimpleDocumentStore, top_k: int, **kwargs):
        # 必须先调用父类 __init__（BaseNodePostprocessor 是 Pydantic BaseModel）
        super().__init__(**kwargs)
        self._docstore = parent_docstore
        self._top_k = top_k

    def _postprocess_nodes(self, nodes, query_bundle=None):
        """实现 BaseNodePostprocessor 的抽象方法。父类的 postprocess_nodes /
        apostprocess_nodes / _apostprocess_nodes 均通过此方法驱动。"""
        from llama_index.core.schema import NodeWithScore

        seen_ids: dict = {}   # node_id -> NodeWithScore（去重）

        for node_with_score in nodes:
            node = node_with_score.node
            node_type = node.metadata.get("node_type", "")

            if node_type == "parent":
                # 已是父节点，直接保留（注入 merged_from_children 若尚未注入）
                if "merged_from_children" not in node.metadata:
                    node.metadata["merged_from_children"] = []
                nid = node.node_id
                if nid not in seen_ids or node_with_score.score > seen_ids[nid].score:
                    seen_ids[nid] = node_with_score

            else:
                # 子节点：提升为父节点
                parent_id = node.metadata.get("parent_id")
                if not parent_id:
                    # 无 parent_id，保留子节点原样
                    nid = node.node_id
                    if nid not in seen_ids:
                        seen_ids[nid] = node_with_score
                    continue

                try:
                    parent_node = self._docstore.get_document(parent_id)
                except Exception:
                    parent_node = None

                if parent_node is None:
                    # 找不到父节点，保留子节点
                    nid = node.node_id
                    if nid not in seen_ids:
                        seen_ids[nid] = node_with_score
                    continue

                # 注入 merged_from_children 字段
                existing = parent_node.metadata.get("merged_from_children", [])
                if node.node_id not in existing:
                    existing = list(existing) + [node.node_id]
                parent_node.metadata["merged_from_children"] = existing

                # 用子节点分数作为父节点分数（取最高）
                score = node_with_score.score or 0.0
                if parent_id not in seen_ids or score > (seen_ids[parent_id].score or 0.0):
                    seen_ids[parent_id] = NodeWithScore(node=parent_node, score=score)

        # 按分数降序，截取 top_k
        result = sorted(seen_ids.values(), key=lambda x: x.score or 0.0, reverse=True)
        return result[: self._top_k]


def build_chat_engine(use_hyde: bool = True) -> CondensePlusContextChatEngine:
    """
    加载多轮对话引擎（GEN-001）。

    基于 load_query_engine() 的检索器，包装为 CondensePlusContextChatEngine，
    支持多轮对话历史和上下文连贯追问。

    对话历史管理：
        - 使用 ChatMemoryBuffer 存储对话历史，token_limit=4096（约 10 轮对话）
        - 每个 Chainlit session 独立创建 ChatEngine 实例，不同用户之间不串话
        - 追问时，LLM 先将历史对话 + 新问题压缩为独立问题，再进行检索

    Args:
        use_hyde: 是否在底层检索中启用 HyDE 查询变换，默认 True。

    Returns:
        CondensePlusContextChatEngine: 已配置好的多轮对话引擎实例

    Raises:
        FileNotFoundError: ChromaDB 索引目录不存在时抛出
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
    child_collection_name = _get_collection_name(chroma_client)
    print(f"   📦 子节点 collection：{child_collection_name}")

    chroma_collection = chroma_client.get_collection(child_collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    index = VectorStoreIndex.from_vector_store(vector_store)

    # ── 3. 构建混合检索器（子节点层）──────────────────────────
    candidate_k = settings.TOP_K * 3
    vector_retriever = index.as_retriever(similarity_top_k=candidate_k)

    print(f"   📚 加载子节点文本，构建 BM25 索引...")
    all_child_nodes = _load_all_nodes_from_chroma(chroma_client, child_collection_name)
    bm25_retriever = BM25Retriever.from_defaults(
        nodes=all_child_nodes,
        similarity_top_k=candidate_k,
        language="zh",
        verbose=False,
    )

    fusion_retriever = QueryFusionRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        llm=llm,
        similarity_top_k=candidate_k,
        num_queries=1,
        mode=FUSION_MODES.RECIPROCAL_RANK,
        use_async=False,
        verbose=False,
    )

    # ── 4. 构建父节点 docstore ────────────────────────────────
    print(f"   🗂️  加载父节点，构建 docstore...")
    parent_docstore = _build_parent_docstore(chroma_client)
    parent_count = len(list(parent_docstore.docs.values()))
    print(f"   ✅ 父节点 docstore：{parent_count} 个父节点")

    # ── 5. 构建 AutoMergingRetriever ─────────────────────────
    storage_ctx = StorageContext.from_defaults(docstore=parent_docstore)
    auto_merging_retriever = AutoMergingRetriever(
        vector_retriever=fusion_retriever,
        storage_context=storage_ctx,
        simple_ratio_thresh=0.4,
        verbose=False,  # ChatEngine 模式下减少冗余输出
    )

    # ── 6. 构建后处理器（Reranker + LongContextReorder + Promoter）──
    reranker = _BGEReranker(
        model_name="BAAI/bge-reranker-base",
        top_n=settings.TOP_K,
    )
    long_context_reorder = LongContextReorder()
    parent_promoter = _ChildToParentPromoter(
        parent_docstore=parent_docstore,
        top_k=settings.TOP_K * 2,
    )

    # ── 7. 构建 CondensePlusContextChatEngine ────────────────
    # token_limit=4096：约保留最近 10 轮对话历史，防止 context window 溢出
    # CondensePlusContextChatEngine 工作流：
    #   1. 将历史对话 + 新问题压缩为独立的检索查询（Condense 步骤）
    #   2. 用压缩后的查询检索知识库（Context 步骤）
    #   3. 结合历史对话 + 检索结果生成最终回答
    # 注意：HyDE 在 ChatEngine 模式下通过 CondensePlusContextChatEngine 内部的
    #       condense 步骤实现类似效果（将追问压缩为独立问题），无需额外包装
    memory = ChatMemoryBuffer.from_defaults(token_limit=4096)

    chat_engine = CondensePlusContextChatEngine.from_defaults(
        retriever=auto_merging_retriever,
        llm=llm,
        memory=memory,
        node_postprocessors=[reranker, long_context_reorder, parent_promoter],
        verbose=False,
    )

    print(f"   💬 CondensePlusContextChatEngine：已启用（多轮对话，memory token_limit=4096）")
    return chat_engine

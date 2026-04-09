"""
src/indexer.py
索引构建逻辑模块：读取 docs/ 目录文档，用 HierarchicalNodeParser 分层切分后存入 ChromaDB。

对外接口：
    build_index(dry_run=False) -> dict | None
        dry_run=False：全量构建，写入 ChromaDB，返回 None
        dry_run=True ：只切分不写库，返回 {'parent_nodes': N, 'child_nodes': M}

ChromaDB 集合约定：
    pm_knowledge_parent  — 父节点（chunk_size=1024），供生成阶段使用
    pm_knowledge_child   — 子节点（chunk_size=256），供检索阶段使用
"""

import sys
import chromadb
from pathlib import Path
from typing import Optional

from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext,
    Settings,
)
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes, get_root_nodes
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.config import settings

# ── 分层切分参数 ────────────────────────────────────────────
# 父节点：1024 token，用于生成阶段提供完整上下文
# 子节点：256 token，用于检索阶段精确匹配
PARENT_CHUNK_SIZE = 1024
CHILD_CHUNK_SIZE = 256

# ChromaDB collection 名称约定
COLLECTION_PARENT = "pm_knowledge_parent"
COLLECTION_CHILD = "pm_knowledge_child"


def _setup_embed_model() -> OpenAIEmbedding:
    """初始化并返回 Embedding 模型，同时注入 LlamaIndex 全局 Settings"""
    embed_model = OpenAIEmbedding(
        model=settings.EMBED_MODEL,
        api_key=settings.API_KEY,
        api_base=settings.API_BASE_URL,
        embed_batch_size=32,
    )
    Settings.embed_model = embed_model
    Settings.llm = None  # 索引阶段不需要 LLM
    return embed_model


def _reset_collection(client: chromadb.PersistentClient, name: str):
    """删除并重建指定 collection（幂等）"""
    try:
        client.delete_collection(name)
        print(f"   ♻️  已清除旧集合：{name}")
    except Exception:
        pass
    return client.get_or_create_collection(
        name,
        metadata={"hnsw:space": "cosine"},
    )


def build_index(dry_run: bool = False) -> Optional[dict]:
    """
    构建分层 RAG 知识库索引。

    Args:
        dry_run: 若为 True，只切分文档不写入 ChromaDB，返回节点统计字典。
                 若为 False，全量构建并写入 ChromaDB，返回 None。

    Returns:
        dry_run=True  时返回 {'parent_nodes': int, 'child_nodes': int}
        dry_run=False 时返回 None
    """
    print("=" * 60)
    if dry_run:
        print("🔍 [dry_run] 分层切分预览（不写入 ChromaDB）")
    else:
        print("🚀 开始构建 RAG 知识库索引（分层索引）")
    print("=" * 60)

    # 1. 加载 Embedding 模型（dry_run 时跳过，节省时间）
    if not dry_run:
        print(f"\n📦 加载云端 Embedding 模型：{settings.EMBED_MODEL}")
        _setup_embed_model()
        print("✅ 嵌入模型加载完成")

    # 2. 读取文档
    docs_dir = settings.DOCS_DIR
    print(f"\n📂 读取文档目录：{docs_dir}")
    if not Path(docs_dir).exists():
        print(f"❌ 文档目录不存在：{docs_dir}")
        sys.exit(1)

    documents = SimpleDirectoryReader(
        input_dir=docs_dir,
        recursive=True,
        filename_as_id=True,
        required_exts=[".md", ".txt", ".pdf"],
    ).load_data()

    print(f"✅ 共加载 {len(documents)} 个文档")
    for doc in documents:
        fname = Path(doc.metadata.get("file_name", "未知")).name
        print(f"   - {fname}（{len(doc.text)} 字符）")

    # 3. HierarchicalNodeParser 分层切分
    #    chunk_sizes=[PARENT_CHUNK_SIZE, CHILD_CHUNK_SIZE] 表示：
    #    先按 1024 切父节点，再按 256 切子节点，子节点携带 parent_node 引用
    print(f"\n✂️  分层切分文档（父节点={PARENT_CHUNK_SIZE} token，子节点={CHILD_CHUNK_SIZE} token）...")
    parser = HierarchicalNodeParser.from_defaults(
        chunk_sizes=[PARENT_CHUNK_SIZE, CHILD_CHUNK_SIZE],
    )
    all_nodes = parser.get_nodes_from_documents(documents)

    # 分离父节点（根节点）和子节点（叶节点）
    parent_nodes = get_root_nodes(all_nodes)
    child_nodes = get_leaf_nodes(all_nodes)

    # 过滤掉文本过短的节点（通常是标题行或空白块）
    parent_nodes = [n for n in parent_nodes if len(n.text.strip()) >= 50]
    child_nodes = [n for n in child_nodes if len(n.text.strip()) >= 20]

    # 为子节点注入 parent_id，便于后续 AutoMergingRetriever 追溯
    for node in child_nodes:
        if node.parent_node:
            node.metadata["parent_id"] = node.parent_node.node_id
        node.metadata["node_type"] = "child"

    for node in parent_nodes:
        node.metadata["node_type"] = "parent"

    print(f"✅ 切分完成：父节点 {len(parent_nodes)} 个，子节点 {len(child_nodes)} 个")
    assert len(child_nodes) > len(parent_nodes), (
        f"子节点数量（{len(child_nodes)}）应大于父节点数量（{len(parent_nodes)}），请检查文档内容"
    )

    # dry_run 模式：只返回统计，不写库
    if dry_run:
        stats = {"parent_nodes": len(parent_nodes), "child_nodes": len(child_nodes)}
        print(f"\n[dry_run] 统计结果：{stats}")
        return stats

    # 4. 初始化 ChromaDB，分别创建父/子两个 collection
    chroma_dir = settings.CHROMA_DIR
    print(f"\n🗄️  初始化 ChromaDB（存储路径：{chroma_dir}）...")
    Path(chroma_dir).mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=chroma_dir)

    # 同时清理旧的单集合（兼容 INFRA-002 遗留的 pm_knowledge collection）
    for legacy_name in [settings.COLLECTION_NAME]:
        try:
            chroma_client.delete_collection(legacy_name)
            print(f"   ♻️  已清除旧集合（兼容清理）：{legacy_name}")
        except Exception:
            pass

    parent_collection = _reset_collection(chroma_client, COLLECTION_PARENT)
    child_collection = _reset_collection(chroma_client, COLLECTION_CHILD)
    print("✅ ChromaDB 初始化完成（父/子两个 collection）")

    # 5. 向量化并写入 ChromaDB
    #    子节点写入 pm_knowledge_child（检索用）
    print(f"\n🔢 向量化子节点（{len(child_nodes)} 个，用于检索）...")
    child_vector_store = ChromaVectorStore(chroma_collection=child_collection)
    child_storage_ctx = StorageContext.from_defaults(vector_store=child_vector_store)
    VectorStoreIndex(
        child_nodes,
        storage_context=child_storage_ctx,
        show_progress=True,
    )
    print("✅ 子节点向量化完成")

    #    父节点写入 pm_knowledge_parent（生成用，AutoMergingRetriever 合并时使用）
    print(f"\n🔢 向量化父节点（{len(parent_nodes)} 个，用于生成）...")
    parent_vector_store = ChromaVectorStore(chroma_collection=parent_collection)
    parent_storage_ctx = StorageContext.from_defaults(vector_store=parent_vector_store)
    VectorStoreIndex(
        parent_nodes,
        storage_context=parent_storage_ctx,
        show_progress=True,
    )
    print("✅ 父节点向量化完成")

    # 6. 打印统计信息
    print(f"\n📊 索引统计：")
    print(f"   - 文档数量：{len(documents)}")
    print(f"   - 父节点数量：{len(parent_nodes)}（chunk_size={PARENT_CHUNK_SIZE}，collection={COLLECTION_PARENT}）")
    print(f"   - 子节点数量：{len(child_nodes)}（chunk_size={CHILD_CHUNK_SIZE}，collection={COLLECTION_CHILD}）")
    print(f"   - 存储路径：{chroma_dir}")

    print("\n" + "=" * 60)
    print("🎉 分层索引构建完成！现在可以运行 app.py 启动对话界面")
    print("   运行命令：uv run chainlit run app.py")
    print("=" * 60)

    return None

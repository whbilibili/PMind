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

节点 metadata 字段（INDEX-002 注入）：
    doc_title   — 文档标题，从文件名解析（如 "01_AI趋势总览.md" → "AI趋势总览"）
    doc_type    — 文档类型枚举：trend/career/methodology/skills/interview
    section     — 节点所属的一级标题（## 级别），无法提取时为空字符串
    node_type   — "parent" 或 "child"
    parent_id   — 子节点专有，指向父节点的 node_id
"""

import re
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
from llama_index.core.schema import BaseNode
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.config import settings

# ── 分层切分参数 ────────────────────────────────────────────
PARENT_CHUNK_SIZE = 1024
CHILD_CHUNK_SIZE = 256

# ChromaDB collection 名称约定
COLLECTION_PARENT = "pm_knowledge_parent"
COLLECTION_CHILD = "pm_knowledge_child"

# ── doc_type 映射表（文件名前缀 → 枚举值）──────────────────
_DOC_TYPE_MAP: dict[str, str] = {
    "01": "trend",
    "02": "career",
    "03": "methodology",
    "04": "skills",
    "05": "interview",
}


def _parse_doc_title(file_name: str) -> str:
    """
    从文件名解析文档标题，去掉前缀数字和下划线。
    例：'01_AI趋势总览.md' → 'AI趋势总览'
         'architecture.md'  → 'architecture'
    """
    stem = Path(file_name).stem          # 去掉扩展名
    # 去掉形如 "01_" 的前缀
    title = re.sub(r"^\d+_", "", stem)
    return title


def _parse_doc_type(file_name: str) -> str:
    """
    从文件名前缀映射 doc_type 枚举。
    例：'01_AI趋势总览.md' → 'trend'
         'architecture.md'  → 'other'
    """
    stem = Path(file_name).stem
    prefix_match = re.match(r"^(\d+)_", stem)
    if prefix_match:
        prefix = prefix_match.group(1)
        return _DOC_TYPE_MAP.get(prefix, "other")
    return "other"


def _extract_section(text: str) -> str:
    """
    从节点文本中提取所属的一级标题（## 级别）。
    策略：取文本中第一个 ## 开头的行作为 section。
    若节点文本本身不含 ## 标题，返回空字符串。
    """
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            return stripped[3:].strip()
    return ""


def _inject_metadata(nodes: list[BaseNode], file_name: str) -> None:
    """
    为节点列表批量注入结构化 metadata。
    直接修改传入的节点对象（in-place）。

    注入字段：
        doc_title  — 文档标题
        doc_type   — 文档类型枚举
        section    — 所属一级标题（## 级别），无则为空字符串
    """
    doc_title = _parse_doc_title(file_name)
    doc_type = _parse_doc_type(file_name)

    for node in nodes:
        node.metadata["doc_title"] = doc_title
        node.metadata["doc_type"] = doc_type
        # section：优先从节点自身文本提取，提取不到则保留已有值（父节点可能已有）
        if not node.metadata.get("section"):
            node.metadata["section"] = _extract_section(node.text)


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
    构建分层 RAG 知识库索引，并为所有节点注入结构化 metadata。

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
        print("🚀 开始构建 RAG 知识库索引（分层索引 + 元数据注入）")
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
    print(f"\n✂️  分层切分文档（父节点={PARENT_CHUNK_SIZE} token，子节点={CHILD_CHUNK_SIZE} token）...")
    parser = HierarchicalNodeParser.from_defaults(
        chunk_sizes=[PARENT_CHUNK_SIZE, CHILD_CHUNK_SIZE],
    )
    all_nodes = parser.get_nodes_from_documents(documents)

    # 分离父节点（根节点）和子节点（叶节点）
    parent_nodes = get_root_nodes(all_nodes)
    child_nodes = get_leaf_nodes(all_nodes)

    # 过滤掉文本过短的节点
    parent_nodes = [n for n in parent_nodes if len(n.text.strip()) >= 50]
    child_nodes = [n for n in child_nodes if len(n.text.strip()) >= 20]

    # 4. 注入基础 metadata（node_type / parent_id）
    for node in child_nodes:
        if node.parent_node:
            node.metadata["parent_id"] = node.parent_node.node_id
        node.metadata["node_type"] = "child"

    for node in parent_nodes:
        node.metadata["node_type"] = "parent"

    # 5. 注入结构化 metadata（INDEX-002）：doc_title / doc_type / section
    #    按文档分组注入，确保每个节点的 metadata 与其来源文档对应
    print("\n🏷️  注入结构化 metadata（doc_title / doc_type / section）...")

    # 建立 node_id → file_name 的映射（通过 source_node 关系追溯）
    # LlamaIndex 节点的 metadata 中已包含 file_name（由 SimpleDirectoryReader 注入）
    for node in parent_nodes + child_nodes:
        file_name = node.metadata.get("file_name", "")
        if file_name:
            _inject_metadata([node], Path(file_name).name)

    # 验证注入结果（抽样打印）
    sample_child = next((n for n in child_nodes if n.metadata.get("doc_type")), None)
    if sample_child:
        print(f"   ✅ 示例子节点 metadata：doc_type={sample_child.metadata['doc_type']}, "
              f"doc_title={sample_child.metadata['doc_title']}, "
              f"section={sample_child.metadata.get('section', '')!r}")

    print(f"✅ 切分完成：父节点 {len(parent_nodes)} 个，子节点 {len(child_nodes)} 个")
    assert len(child_nodes) > len(parent_nodes), (
        f"子节点数量（{len(child_nodes)}）应大于父节点数量（{len(parent_nodes)}），请检查文档内容"
    )

    # dry_run 模式：只返回统计，不写库
    if dry_run:
        stats = {"parent_nodes": len(parent_nodes), "child_nodes": len(child_nodes)}
        print(f"\n[dry_run] 统计结果：{stats}")
        return stats

    # 6. 初始化 ChromaDB，分别创建父/子两个 collection
    chroma_dir = settings.CHROMA_DIR
    print(f"\n🗄️  初始化 ChromaDB（存储路径：{chroma_dir}）...")
    Path(chroma_dir).mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=chroma_dir)

    # 清理旧的单集合（兼容 INFRA-002 遗留的 pm_knowledge collection）
    for legacy_name in [settings.COLLECTION_NAME]:
        try:
            chroma_client.delete_collection(legacy_name)
            print(f"   ♻️  已清除旧集合（兼容清理）：{legacy_name}")
        except Exception:
            pass

    parent_collection = _reset_collection(chroma_client, COLLECTION_PARENT)
    child_collection = _reset_collection(chroma_client, COLLECTION_CHILD)
    print("✅ ChromaDB 初始化完成（父/子两个 collection）")

    # 7. 向量化并写入 ChromaDB
    print(f"\n🔢 向量化子节点（{len(child_nodes)} 个，用于检索）...")
    child_vector_store = ChromaVectorStore(chroma_collection=child_collection)
    child_storage_ctx = StorageContext.from_defaults(vector_store=child_vector_store)
    VectorStoreIndex(
        child_nodes,
        storage_context=child_storage_ctx,
        show_progress=True,
    )
    print("✅ 子节点向量化完成")

    print(f"\n🔢 向量化父节点（{len(parent_nodes)} 个，用于生成）...")
    parent_vector_store = ChromaVectorStore(chroma_collection=parent_collection)
    parent_storage_ctx = StorageContext.from_defaults(vector_store=parent_vector_store)
    VectorStoreIndex(
        parent_nodes,
        storage_context=parent_storage_ctx,
        show_progress=True,
    )
    print("✅ 父节点向量化完成")

    # 8. 打印统计信息
    print(f"\n📊 索引统计：")
    print(f"   - 文档数量：{len(documents)}")
    print(f"   - 父节点数量：{len(parent_nodes)}（chunk_size={PARENT_CHUNK_SIZE}，collection={COLLECTION_PARENT}）")
    print(f"   - 子节点数量：{len(child_nodes)}（chunk_size={CHILD_CHUNK_SIZE}，collection={COLLECTION_CHILD}）")
    print(f"   - 存储路径：{chroma_dir}")
    print(f"   - metadata 字段：doc_title / doc_type / section / node_type / parent_id")

    print("\n" + "=" * 60)
    print("🎉 分层索引构建完成！现在可以运行 app.py 启动对话界面")
    print("   运行命令：uv run chainlit run app.py")
    print("=" * 60)

    return None

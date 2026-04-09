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

增量更新机制（INDEX-003）：
    docstore 持久化路径：data/docstore.json
    策略：对每个文档计算 SHA-256 hash，与 docstore 中记录的 hash 比对。
          hash 未变更的文档跳过向量化；新增/修改的文档重新切分并写入 ChromaDB。
          删除的文档从 ChromaDB 中清除对应节点。
    控制台输出：'X 个文档已更新，Y 个文档跳过（未变更）'
"""

import hashlib
import json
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

# docstore 持久化路径（INDEX-003 增量更新）
DOCSTORE_PATH = "./data/docstore.json"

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


def _compute_file_hash(file_path: str) -> str:
    """
    计算文件内容的 SHA-256 hash，用于增量更新的变更检测。

    Args:
        file_path: 文件绝对或相对路径

    Returns:
        十六进制 hash 字符串（64 位）
    """
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def _load_docstore(docstore_path: str) -> dict[str, str]:
    """
    从 JSON 文件加载 docstore（文件路径 → hash 的映射）。
    文件不存在时返回空字典（首次运行场景）。

    Args:
        docstore_path: docstore JSON 文件路径

    Returns:
        {file_path: sha256_hash} 字典
    """
    path = Path(docstore_path)
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("file_hashes", {})
    except (json.JSONDecodeError, KeyError):
        return {}


def _save_docstore(docstore_path: str, file_hashes: dict[str, str]) -> None:
    """
    将 docstore（文件路径 → hash 的映射）持久化到 JSON 文件。

    Args:
        docstore_path: docstore JSON 文件路径
        file_hashes: {file_path: sha256_hash} 字典
    """
    path = Path(docstore_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"file_hashes": file_hashes}, f, ensure_ascii=False, indent=2)


def _get_changed_documents(
    documents: list,
    stored_hashes: dict[str, str],
) -> tuple[list, list, list]:
    """
    对比当前文档列表与 docstore 中记录的 hash，找出变更情况。

    Args:
        documents: SimpleDirectoryReader 加载的文档列表
        stored_hashes: docstore 中已记录的 {file_path: hash} 字典

    Returns:
        (changed_docs, unchanged_docs, deleted_file_paths) 三元组：
            changed_docs       — 新增或内容变更的文档（需要重新向量化）
            unchanged_docs     — hash 未变更的文档（跳过）
            deleted_file_paths — 在 docstore 中存在但当前 docs/ 中已删除的文件路径
    """
    current_hashes: dict[str, str] = {}
    changed_docs = []
    unchanged_docs = []

    for doc in documents:
        file_path = doc.metadata.get("file_path", "")
        if not file_path:
            # 无法获取路径的文档，保守处理为需要更新
            changed_docs.append(doc)
            continue

        current_hash = _compute_file_hash(file_path)
        current_hashes[file_path] = current_hash

        if stored_hashes.get(file_path) == current_hash:
            unchanged_docs.append(doc)
        else:
            changed_docs.append(doc)

    # 找出已删除的文件（在 docstore 中有记录，但当前不存在）
    deleted_file_paths = [
        fp for fp in stored_hashes if fp not in current_hashes
    ]

    return changed_docs, unchanged_docs, deleted_file_paths


def _delete_nodes_by_file(
    chroma_client: chromadb.PersistentClient,
    collection_name: str,
    file_path: str,
) -> int:
    """
    从指定 ChromaDB collection 中删除属于某个文件的所有节点。

    Args:
        chroma_client: ChromaDB 客户端
        collection_name: collection 名称
        file_path: 文件路径（与节点 metadata 中的 file_path 字段匹配）

    Returns:
        删除的节点数量
    """
    try:
        collection = chroma_client.get_collection(collection_name)
    except Exception:
        return 0

    # 查询该文件对应的所有节点 ID
    results = collection.get(
        where={"file_path": file_path},
        include=[],  # 只需要 IDs
    )
    ids_to_delete = results.get("ids", [])
    if ids_to_delete:
        collection.delete(ids=ids_to_delete)
    return len(ids_to_delete)


def _upsert_nodes_to_collection(
    chroma_client: chromadb.PersistentClient,
    collection_name: str,
    nodes: list[BaseNode],
    file_path: str,
) -> None:
    """
    将节点写入 ChromaDB collection（先删除该文件的旧节点，再插入新节点）。
    这样可以保证增量更新时不产生重复数据。

    Args:
        chroma_client: ChromaDB 客户端
        collection_name: collection 名称
        nodes: 要写入的节点列表
        file_path: 节点来源文件路径（用于删除旧节点）
    """
    if not nodes:
        return

    # 先删除该文件的旧节点
    _delete_nodes_by_file(chroma_client, collection_name, file_path)

    # 获取 collection
    collection = chroma_client.get_or_create_collection(
        collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_ctx = StorageContext.from_defaults(vector_store=vector_store)
    VectorStoreIndex(nodes, storage_context=storage_ctx, show_progress=False)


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
    构建分层 RAG 知识库索引，支持增量更新（INDEX-003）。

    增量更新策略：
        - 首次运行：全量构建，写入所有文档的节点，保存 docstore
        - 后续运行：对比文件 hash，只处理新增/修改的文档，跳过未变更文档
        - 删除文档：从 ChromaDB 中清除对应节点，从 docstore 中移除记录

    Args:
        dry_run: 若为 True，只切分文档不写入 ChromaDB，返回节点统计字典。
                 若为 False，增量构建并写入 ChromaDB，返回 None。

    Returns:
        dry_run=True  时返回 {'parent_nodes': int, 'child_nodes': int}
        dry_run=False 时返回 None
    """
    print("=" * 60)
    if dry_run:
        print("🔍 [dry_run] 分层切分预览（不写入 ChromaDB）")
    else:
        print("🚀 开始构建 RAG 知识库索引（分层索引 + 增量更新）")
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

    print(f"✅ 共扫描到 {len(documents)} 个文档")

    # dry_run 模式：跳过增量逻辑，直接全量切分
    if dry_run:
        parser = HierarchicalNodeParser.from_defaults(
            chunk_sizes=[PARENT_CHUNK_SIZE, CHILD_CHUNK_SIZE],
        )
        all_nodes = parser.get_nodes_from_documents(documents)
        parent_nodes = [n for n in get_root_nodes(all_nodes) if len(n.text.strip()) >= 50]
        child_nodes = [n for n in get_leaf_nodes(all_nodes) if len(n.text.strip()) >= 20]
        stats = {"parent_nodes": len(parent_nodes), "child_nodes": len(child_nodes)}
        print(f"\n[dry_run] 统计结果：{stats}")
        return stats

    # 3. 增量更新：加载 docstore，比对文件 hash
    docstore_path = DOCSTORE_PATH
    stored_hashes = _load_docstore(docstore_path)
    is_first_run = len(stored_hashes) == 0

    if is_first_run:
        print("\n📋 首次运行，将全量构建索引...")
        changed_docs = documents
        unchanged_docs = []
        deleted_file_paths = []
    else:
        print(f"\n🔍 检测文档变更（docstore：{docstore_path}）...")
        changed_docs, unchanged_docs, deleted_file_paths = _get_changed_documents(
            documents, stored_hashes
        )

    # 打印变更摘要
    print(f"   📝 {len(changed_docs)} 个文档需要更新（新增/修改）")
    print(f"   ⏭️  {len(unchanged_docs)} 个文档跳过（未变更）")
    if deleted_file_paths:
        print(f"   🗑️  {len(deleted_file_paths)} 个文档已删除，将清除对应节点")

    # 如果没有任何变更，直接退出
    if not changed_docs and not deleted_file_paths:
        print(f"\n✅ 0 个文档需要更新，索引已是最新状态，跳过构建。")
        return None

    # 4. 初始化 ChromaDB
    chroma_dir = settings.CHROMA_DIR
    print(f"\n🗄️  连接 ChromaDB（存储路径：{chroma_dir}）...")
    Path(chroma_dir).mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=chroma_dir)

    # 首次运行时：清理旧的单集合（兼容 INFRA-002 遗留的 pm_knowledge collection）
    if is_first_run:
        for legacy_name in [settings.COLLECTION_NAME]:
            try:
                chroma_client.delete_collection(legacy_name)
                print(f"   ♻️  已清除旧集合（兼容清理）：{legacy_name}")
            except Exception:
                pass
        # 首次运行时重建两个 collection
        _reset_collection(chroma_client, COLLECTION_PARENT)
        _reset_collection(chroma_client, COLLECTION_CHILD)
        print("✅ ChromaDB 初始化完成（父/子两个 collection）")
    else:
        print("✅ ChromaDB 连接成功")

    # 5. 处理已删除的文档：从 ChromaDB 中清除对应节点
    if deleted_file_paths:
        print(f"\n🗑️  清除已删除文档的节点...")
        for file_path in deleted_file_paths:
            parent_deleted = _delete_nodes_by_file(chroma_client, COLLECTION_PARENT, file_path)
            child_deleted = _delete_nodes_by_file(chroma_client, COLLECTION_CHILD, file_path)
            fname = Path(file_path).name
            print(f"   - {fname}：删除父节点 {parent_deleted} 个，子节点 {child_deleted} 个")
            # 从 stored_hashes 中移除
            stored_hashes.pop(file_path, None)

    # 6. 处理变更文档：切分 → 注入 metadata → 写入 ChromaDB
    total_parent_written = 0
    total_child_written = 0

    if changed_docs:
        print(f"\n✂️  切分并向量化 {len(changed_docs)} 个变更文档...")
        parser = HierarchicalNodeParser.from_defaults(
            chunk_sizes=[PARENT_CHUNK_SIZE, CHILD_CHUNK_SIZE],
        )

        for doc in changed_docs:
            file_path = doc.metadata.get("file_path", "")
            file_name = Path(file_path).name if file_path else "未知"
            print(f"\n   📄 处理：{file_name}")

            # 切分单个文档
            all_nodes = parser.get_nodes_from_documents([doc])
            doc_parent_nodes = [n for n in get_root_nodes(all_nodes) if len(n.text.strip()) >= 50]
            doc_child_nodes = [n for n in get_leaf_nodes(all_nodes) if len(n.text.strip()) >= 20]

            # 注入基础 metadata（node_type / parent_id）
            for node in doc_child_nodes:
                if node.parent_node:
                    node.metadata["parent_id"] = node.parent_node.node_id
                node.metadata["node_type"] = "child"
            for node in doc_parent_nodes:
                node.metadata["node_type"] = "parent"

            # 注入结构化 metadata（doc_title / doc_type / section）
            for node in doc_parent_nodes + doc_child_nodes:
                fn = node.metadata.get("file_name", "")
                if fn:
                    _inject_metadata([node], Path(fn).name)

            # 写入 ChromaDB（先删旧节点，再插新节点）
            _upsert_nodes_to_collection(chroma_client, COLLECTION_PARENT, doc_parent_nodes, file_path)
            _upsert_nodes_to_collection(chroma_client, COLLECTION_CHILD, doc_child_nodes, file_path)

            total_parent_written += len(doc_parent_nodes)
            total_child_written += len(doc_child_nodes)
            print(f"      ✅ 父节点 {len(doc_parent_nodes)} 个，子节点 {len(doc_child_nodes)} 个 → 已写入 ChromaDB")

            # 更新 stored_hashes（记录最新 hash）
            if file_path:
                stored_hashes[file_path] = _compute_file_hash(file_path)

    # 7. 持久化 docstore（保存最新 hash 状态）
    _save_docstore(docstore_path, stored_hashes)
    print(f"\n💾 docstore 已更新：{docstore_path}（记录 {len(stored_hashes)} 个文档的 hash）")

    # 8. 打印最终统计
    print(f"\n📊 本次构建统计：")
    print(f"   - {len(changed_docs)} 个文档已更新，{len(unchanged_docs)} 个文档跳过（未变更）")
    if deleted_file_paths:
        print(f"   - {len(deleted_file_paths)} 个文档已删除，对应节点已清除")
    print(f"   - 本次写入父节点：{total_parent_written} 个（collection={COLLECTION_PARENT}）")
    print(f"   - 本次写入子节点：{total_child_written} 个（collection={COLLECTION_CHILD}）")
    print(f"   - 存储路径：{chroma_dir}")

    print("\n" + "=" * 60)
    print("🎉 索引构建完成！现在可以运行 app.py 启动对话界面")
    print("   运行命令：uv run chainlit run app.py")
    print("=" * 60)

    return None

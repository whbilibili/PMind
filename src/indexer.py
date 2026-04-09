"""
src/indexer.py
索引构建逻辑模块：读取 docs/ 目录文档，向量化后存入 ChromaDB。

对外接口：
    build_index() -> None   全量构建索引
"""

import sys
import chromadb
from pathlib import Path

from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext,
    Settings,
)
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.config import settings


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


def build_index() -> None:
    """
    全量构建 RAG 知识库索引。

    流程：
    1. 初始化 Embedding 模型
    2. 读取 docs/ 目录下的所有文档
    3. 按 Markdown 标题层级切分，过长节点二次切分
    4. 初始化 ChromaDB（清除旧集合，重新创建）
    5. 向量化并写入 ChromaDB
    """
    print("=" * 60)
    print("🚀 开始构建 RAG 知识库索引")
    print("=" * 60)

    # 1. 加载 Embedding 模型
    print(f"\n📦 加载云端 Embedding 模型：{settings.EMBED_MODEL}")
    _setup_embed_model()
    print("✅ 嵌入模型加载完成（云端，无需本地下载）")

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

    # 3. 文档切分（Markdown 按标题层级切分，效果更好）
    print("\n✂️  切分文档...")
    md_splitter = MarkdownNodeParser()
    # 对过长的节点再做二次切分（当前阶段保留，INDEX-001 会替换为 HierarchicalNodeParser）
    sentence_splitter = SentenceSplitter(  # noqa: F841 — 预留给后续 INDEX-001 使用
        chunk_size=512,
        chunk_overlap=64,
    )

    nodes = md_splitter.get_nodes_from_documents(documents)
    # 过滤掉太短的节点（少于 50 字符，通常是标题行）
    nodes = [n for n in nodes if len(n.text.strip()) >= 50]
    print(f"✅ 切分完成，共 {len(nodes)} 个文本块")

    # 4. 初始化 ChromaDB
    chroma_dir = settings.CHROMA_DIR
    collection_name = settings.COLLECTION_NAME
    print(f"\n🗄️  初始化 ChromaDB（存储路径：{chroma_dir}）...")
    Path(chroma_dir).mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=chroma_dir)

    # 如果集合已存在，先删除（重新构建索引时使用）
    try:
        chroma_client.delete_collection(collection_name)
        print(f"   ♻️  已清除旧索引集合：{collection_name}")
    except Exception:
        pass

    chroma_collection = chroma_client.get_or_create_collection(
        collection_name,
        metadata={"hnsw:space": "cosine"},  # 使用余弦相似度
    )
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    print("✅ ChromaDB 初始化完成")

    # 5. 构建向量索引
    print("\n🔢 开始向量化文档（这一步需要几分钟）...")
    VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        show_progress=True,
    )
    print("✅ 向量化完成！")

    # 6. 打印统计信息
    print(f"\n📊 索引统计：")
    print(f"   - 文档数量：{len(documents)}")
    print(f"   - 文本块数量：{len(nodes)}")
    print(f"   - 存储路径：{chroma_dir}")
    print(f"   - 集合名称：{collection_name}")

    print("\n" + "=" * 60)
    print("🎉 索引构建完成！现在可以运行 app.py 启动对话界面")
    print("   运行命令：uv run chainlit run app.py")
    print("=" * 60)

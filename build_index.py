"""
build_index.py
第一步：读取 docs/ 目录下的所有文档，向量化后存入 ChromaDB
运行方式：uv run python build_index.py
"""

import os
import sys
import chromadb
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 配置（必须在使用配置之前调用）
load_dotenv()

from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext,
    Settings,
)
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.embeddings.openai import OpenAIEmbedding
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

DOCS_DIR        = os.getenv("DOCS_DIR", "./docs")
CHROMA_DIR      = os.getenv("CHROMA_DIR", "./data/chroma")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "pm_knowledge")
API_BASE_URL    = _require_env("API_BASE_URL")
API_KEY         = _require_env("API_KEY")
EMBED_MODEL     = os.getenv("EMBED_MODEL", "text-embedding-3-small")
# ────────────────────────────────────────────────────────────


def build_index():
    print("=" * 60)
    print("🚀 开始构建 RAG 知识库索引")
    print("=" * 60)

    # 1. 加载 Embedding 模型（云端）
    print(f"\n📦 加载云端 Embedding 模型：{EMBED_MODEL}")
    embed_model = OpenAIEmbedding(
        model=EMBED_MODEL,
        api_key=API_KEY,
        api_base=API_BASE_URL,
        embed_batch_size=32,
    )
    Settings.embed_model = embed_model
    # 不使用 LLM（索引阶段不需要）
    Settings.llm = None
    print("✅ 嵌入模型加载完成（云端，无需本地下载）")

    # 2. 读取文档
    print(f"\n📂 读取文档目录：{DOCS_DIR}")
    if not Path(DOCS_DIR).exists():
        print(f"❌ 文档目录不存在：{DOCS_DIR}")
        sys.exit(1)

    documents = SimpleDirectoryReader(
        input_dir=DOCS_DIR,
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
    # 对过长的节点再做二次切分
    sentence_splitter = SentenceSplitter(
        chunk_size=512,
        chunk_overlap=64,
    )

    nodes = md_splitter.get_nodes_from_documents(documents)
    # 过滤掉太短的节点（少于 50 字符，通常是标题行）
    nodes = [n for n in nodes if len(n.text.strip()) >= 50]
    print(f"✅ 切分完成，共 {len(nodes)} 个文本块")

    # 4. 初始化 ChromaDB
    print(f"\n🗄️  初始化 ChromaDB（存储路径：{CHROMA_DIR}）...")
    Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)

    # 如果集合已存在，先删除（重新构建索引时使用）
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
        print(f"   ♻️  已清除旧索引集合：{COLLECTION_NAME}")
    except Exception:
        pass

    chroma_collection = chroma_client.get_or_create_collection(
        COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # 使用余弦相似度
    )
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    print("✅ ChromaDB 初始化完成")

    # 5. 构建向量索引
    print("\n🔢 开始向量化文档（这一步需要几分钟）...")
    index = VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        show_progress=True,
    )
    print("✅ 向量化完成！")

    # 6. 验证索引
    print(f"\n📊 索引统计：")
    print(f"   - 文档数量：{len(documents)}")
    print(f"   - 文本块数量：{len(nodes)}")
    print(f"   - 存储路径：{CHROMA_DIR}")
    print(f"   - 集合名称：{COLLECTION_NAME}")

    print("\n" + "=" * 60)
    print("🎉 索引构建完成！现在可以运行 app.py 启动对话界面")
    print("   运行命令：uv run chainlit run app.py")
    print("=" * 60)


if __name__ == "__main__":
    try:
        build_index()
    except EnvironmentError as e:
        print(e)
        sys.exit(1)

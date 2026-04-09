"""
build_index.py — 薄入口
第一步：读取 docs/ 目录下的所有文档，向量化后存入 ChromaDB
运行方式：uv run python build_index.py

核心逻辑已迁移至 src/indexer.py，本文件只负责：
- 调用 src.indexer.build_index()
- 捕获顶层异常并以非零退出码退出
"""

import sys
from src.indexer import build_index

if __name__ == "__main__":
    try:
        build_index()
    except EnvironmentError as e:
        print(e)
        sys.exit(1)

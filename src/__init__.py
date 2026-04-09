"""
src/ — RAG 系统核心逻辑模块包

模块说明：
- config.py   : 配置加载单例，从 .env 读取所有配置项
- indexer.py  : 索引构建逻辑（向量化、存储 ChromaDB）
- engine.py   : 查询引擎加载逻辑（检索、后处理、LLM 生成）
"""

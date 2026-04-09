# AI产品顾问 · PM知识库 RAG 系统

基于 RAG（检索增强生成）技术搭建的本地知识库问答系统，知识库主题：**2026年AI趋势下，产品经理的转型和进化**。

## 技术栈

| 组件 | 技术选型 | 说明 |
|---|---|---|
| 文档解析 & 索引 | LlamaIndex | 文档加载、切分、索引管理 |
| 嵌入模型 | BGE-M3（BAAI） | 中文效果最佳，本地运行 |
| 向量数据库 | ChromaDB | 本地持久化，零配置 |
| 大语言模型 | qwen2.5:14b（Ollama） | 本地运行，中文能力强 |
| 对话界面 | Chainlit | 简洁的对话 UI |

## 项目结构

```
my-rag/
├── docs/                    # 知识库文档（Markdown）
│   ├── 01_AI趋势总览.md
│   ├── 02_PM转型路径.md
│   ├── 03_AI产品设计方法论.md
│   ├── 04_核心技能与学习路径.md
│   └── 05_实战案例与面试指南.md
├── data/
│   └── chroma/              # ChromaDB 向量数据（自动生成）
├── build_index.py           # 第一步：构建向量索引
├── app.py                   # 第二步：启动对话界面
├── start.sh                 # 一键启动脚本
└── README.md
```

## 快速开始

### 第一次运行

```bash
cd /Users/wanghong/Projects/my-rag

# 方式一：一键启动（推荐）
./start.sh

# 方式二：分步运行
# 步骤1：构建索引（首次运行会下载 BGE-M3 模型，约 2.3GB）
uv run python build_index.py

# 步骤2：启动对话界面
uv run chainlit run app.py
```

### 日常使用

```bash
./start.sh
# 浏览器访问 http://localhost:8000
```

## 添加新文档

1. 将 Markdown/PDF/TXT 文件放入 `docs/` 目录
2. 重新运行 `uv run python build_index.py`（会自动重建索引）
3. 重启 `app.py`

## 常见问题

**Q：启动时报错 "索引目录不存在"**
A：先运行 `uv run python build_index.py` 构建索引

**Q：Ollama 连接失败**
A：运行 `ollama serve` 启动 Ollama 服务

**Q：回答质量不好**
A：可以尝试：
- 优化文档质量（清理格式混乱的内容）
- 调整 `build_index.py` 中的 `chunk_size` 参数
- 调整 `app.py` 中的 `TOP_K` 参数（增大可提升召回率）

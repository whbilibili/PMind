# 系统架构文档
> my-rag · RAG 系统优化工程
> 版本：1.1（已完成全部优化迭代，含 POSTRET-003 Bug 修复）
> 最后更新：2026-04-10

---

## 一、系统全景图

```mermaid
graph TB
    subgraph USER["用户层"]
        U[用户提问]
    end

    subgraph APP["应用层 · app.py"]
        CL[Chainlit UI]
        SESSION[cl.user_session\n对话历史管理]
    end

    subgraph QUERY_LAYER["查询优化层 · src/engine.py"]
        QR[Query Rewriter\nHyDE 假设文档变换]
        ROUTER[RouterQueryEngine\n按 doc_type 路由]
    end

    subgraph RETRIEVAL_LAYER["检索层 · src/engine.py"]
        VR[VectorRetriever\n向量检索 TOP_K×3]
        BM25[BM25Retriever\n关键词检索]
        FUSION[QueryFusionRetriever\nRRF 融合排序]
        AMR[AutoMergingRetriever\n子节点→父节点合并]
    end

    subgraph POSTRET_LAYER["后处理层 · src/engine.py"]
        SIM[SimilarityPostprocessor\n相似度阈值过滤 ≥0.5]
        RERANK[FlagEmbeddingReranker\nBAAI/bge-reranker-base]
        REORDER[LongContextReorder\n缓解 Lost-in-the-Middle]
    end

    subgraph GEN_LAYER["生成层 · src/engine.py + src/prompts.py"]
        PROMPT[动态 Prompt 注入\n按 doc_type 差异化]
        LLM[OpenAILike LLM\ndeepseek-v3-friday]
        STREAM[流式输出\nChainlit Stream]
    end

    subgraph INDEX_LAYER["索引层 · src/indexer.py"]
        DOCS[docs/ 知识库文档\n5篇 Markdown]
        HIER[HierarchicalNodeParser\n父节点1024 / 子节点256]
        META[元数据注入\ndoc_type / section / doc_title]
        EMBED[OpenAI Embedding\ntext-embedding-3-small]
        CHROMA_C[ChromaDB\npm_knowledge_child]
        CHROMA_P[ChromaDB\npm_knowledge_parent]
        DOCSTORE[SimpleDocumentStore\n增量更新 hash 比对]
    end

    subgraph EVAL_LAYER["评估层 · eval/"]
        DATASET[eval_dataset.json\n25题评估集]
        RAGAS[RAGAS 框架\nFaithfulness / Relevance\nPrecision / Recall]
        REPORT[评估报告\nbaseline + compare]
    end

    U --> CL
    CL --> SESSION
    SESSION --> QR
    QR --> ROUTER
    ROUTER --> VR
    ROUTER --> BM25
    VR --> FUSION
    BM25 --> FUSION
    FUSION --> AMR
    AMR --> SIM
    SIM --> RERANK
    RERANK --> REORDER
    REORDER --> PROMPT
    PROMPT --> LLM
    LLM --> STREAM
    STREAM --> CL

    DOCS --> HIER
    HIER --> META
    META --> EMBED
    EMBED --> CHROMA_C
    EMBED --> CHROMA_P
    DOCS --> DOCSTORE

    CHROMA_C --> VR
    CHROMA_C --> BM25
    CHROMA_P --> AMR

    DATASET --> RAGAS
    RAGAS --> REPORT
```

---

## 二、数据流详解

### 2.1 索引构建流（离线，build_index.py 触发）

```mermaid
sequenceDiagram
    participant D as docs/ 文档
    participant DS as SimpleDocumentStore
    participant HP as HierarchicalNodeParser
    participant EM as Embedding API
    participant CC as ChromaDB (child)
    participant CP as ChromaDB (parent)

    Note over D,DS: 增量检测阶段
    D->>DS: 计算文件 hash
    DS-->>D: 返回变更文件列表（跳过未变更）

    Note over D,HP: 切分阶段
    D->>HP: 加载变更文档
    HP->>HP: 按 Markdown 标题切分父节点 (1024 token)
    HP->>HP: 父节点再切分子节点 (256 token)
    HP->>HP: 注入 metadata (doc_type / section / parent_id)

    Note over HP,CC: 向量化阶段
    HP->>EM: 批量发送子节点文本 (batch_size=32)
    EM-->>HP: 返回向量
    HP->>CC: 存储子节点 + 向量
    HP->>CP: 存储父节点（仅文本，不向量化）
```

### 2.2 查询流（在线，用户提问触发）

```mermaid
sequenceDiagram
    participant U as 用户
    participant CL as Chainlit
    participant QR as HyDE 变换
    participant RT as RouterQueryEngine
    participant VR as 向量检索
    participant BM as BM25 检索
    participant AM as AutoMerging
    participant RR as BGE Reranker
    participant LM as LLM

    U->>CL: 输入问题
    CL->>QR: 原始问题
    QR->>LM: 生成假设答案 (HyDE)
    LM-->>QR: 假设答案文本
    QR->>RT: 假设答案向量 + 原始问题

    RT->>RT: 判断 doc_type 路由目标
    RT->>VR: 向量检索 TOP_K×3=18 个候选
    RT->>BM: BM25 检索候选
    VR-->>RT: 向量候选列表
    BM-->>RT: 关键词候选列表
    RT->>RT: RRF 融合排序

    RT->>AM: 融合后的子节点列表
    AM->>AM: 查找父节点，合并上下文
    AM-->>RT: 父节点列表

    RT->>RR: 父节点列表 + 原始问题
    RR-->>RT: 重排后的 TOP_K=6 节点

    RT->>LM: 构建 Prompt (动态注入 + 检索上下文)
    LM-->>CL: 流式生成回答
    CL-->>U: 逐 token 显示 + 来源引用
```

---

## 三、模块职责说明

### src/config.py
从 `.env` 文件加载所有配置项，提供全局 `settings` 单例。
所有其他模块通过 `from src.config import settings` 获取配置，禁止直接读取环境变量。

关键配置项：`API_KEY`、`API_BASE_URL`、`LLM_MODEL`、`EMBED_MODEL`、`TOP_K`、`SIMILARITY_CUTOFF`、`USE_HYDE`、`USE_RERANKER`、`USE_HYBRID_SEARCH`

### src/indexer.py
负责知识库的构建和维护，对外暴露 `build_index(dry_run=False)` 函数。

核心职责：
- 增量检测：通过 SimpleDocumentStore 的 hash 比对，跳过未变更文档
- 分层切分：HierarchicalNodeParser 生成父子节点（1024/256 token）
- 元数据注入：为每个节点注入 `doc_type`、`section`、`doc_title`、`parent_id`
- 双集合存储：子节点存 `pm_knowledge_child`，父节点存 `pm_knowledge_parent`

### src/engine.py
负责查询引擎的构建，对外暴露 `build_chat_engine()` 函数（GEN-001 多轮对话核心入口）。

核心职责：
- 混合检索：VectorRetriever + BM25Retriever → QueryFusionRetriever (RRF)
- 自动合并：AutoMergingRetriever 将子节点检索结果合并为父节点上下文
- 查询变换：HyDEQueryTransform 生成假设答案向量
- 后处理链：SimilarityPostprocessor → FlagEmbeddingReranker（继承 BaseNodePostprocessor，POSTRET-003 修复）→ LongContextReorder
- 路由引擎：RouterQueryEngine 按 doc_type 路由到子引擎
- 多轮对话：CondensePlusContextChatEngine 包装路由引擎，每个 Chainlit session 独立实例，最近 10 轮历史

### src/router_config.py
定义 5 个 QueryEngineTool，每个对应一个 doc_type 的子引擎，附带自然语言描述供路由器判断。

doc_type 映射：
- `trend`：AI技术趋势、大模型、多模态、Agent、RAG 相关问题
- `career`：PM职业转型、AI-Native PM、转型路径相关问题
- `methodology`：AI产品设计方法论、不确定性设计、交互框架相关问题
- `skills`：技能学习、书单、课程、职业发展相关问题
- `interview`：面试准备、高频题目、回答框架、薪资相关问题

### src/prompts.py
定义差异化的 Prompt 片段，按 doc_type 动态注入到 LLM 的 System Prompt 中。

- `trend`：引导模型引用具体数据和时间节点
- `career`：引导模型给出阶段性、可操作的建议
- `methodology`：引导模型给出步骤化的方法论框架
- `skills`：引导模型给出具体的学习资源和时间规划
- `interview`：引导模型给出结构化的回答框架（STAR/ABCD 等）

### eval/run_eval.py
RAGAS 评估脚本，支持三种运行模式：
- 默认模式：对全部 25 题跑评估，输出报告
- `--subset <doc_type>`：只跑指定主题的题目
- `--compare <report1> <report2>`：对比两份报告，输出 delta（delta > 0.05 为显著改进，< -0.05 为退步）

---

## 四、关键技术选型决策

| 决策点 | 选择 | 备选方案 | 选择原因 |
|--------|------|----------|----------|
| 向量数据库 | ChromaDB（本地） | Qdrant、Weaviate | 零配置，本地持久化，适合单机开发 |
| Embedding | text-embedding-3-small（云端） | BGE-M3（本地） | 已有内网 API，避免本地 2.3GB 模型下载 |
| Reranker | BAAI/bge-reranker-base（本地） | Cohere Rerank API | 避免外部 API 依赖，中文效果与 BGE 同源 |
| LLM | deepseek-v3-friday（内网） | qwen2.5:14b（本地 Ollama） | 内网 API 延迟低，无需本地 GPU |
| 切分策略 | HierarchicalNodeParser | MarkdownNodeParser | 父子节点分离，兼顾检索精度和生成上下文完整性 |
| 混合检索融合 | RRF（Reciprocal Rank Fusion） | 加权线性融合 | RRF 对分数量纲不敏感，无需调参 |
| 对话引擎 | CondensePlusContextChatEngine | SimpleChatEngine | 支持追问时自动压缩历史，避免 context 溢出 |
| Reranker 接口 | 继承 BaseNodePostprocessor（POSTRET-003） | 鸭子类型 postprocess_nodes | LlamaIndex 异步路径（aquery/astream_chat）要求严格接口，鸭子类型导致 AttributeError |

---

## 五、技术栈清单

| 组件 | 库 | 版本约束 | 用途 |
|------|----|----------|------|
| Web UI | chainlit | latest | 对话界面 + 流式输出 |
| 向量数据库 | chromadb | latest | 本地持久化向量存储 |
| RAG 框架 | llama-index | latest | 核心 RAG 编排 |
| Embedding | llama-index-embeddings-openai | >=0.6.0 | OpenAI 兼容 Embedding API |
| LLM | llama-index-llms-openai-like | >=0.7.1 | 内网 OpenAI 兼容 LLM |
| BM25 检索 | llama-index-retrievers-bm25 | >=0.7.1 | 关键词混合检索 |
| Reranker | llama-index-postprocessor-flag-embedding-reranker | latest | BGE 重排序 |
| Reranker 模型 | FlagEmbedding | <1.3 | 1.3.x 与 Python 3.13 不兼容 |
| 向量存储适配 | llama-index-vector-stores-chroma | latest | ChromaDB 集成 |
| 评估框架 | ragas | latest | RAGAS 四项指标评估 |
| 配置管理 | python-dotenv | >=1.2.2 | .env 文件加载 |
| Python 版本 | Python | >=3.13 | 项目最低要求 |
| 包管理 | uv | - | 替代 pip，依赖锁定 |

---

## 六、技术债记录

### [TD-001] main.py 为空壳文件
`main.py` 仅包含 `print("Hello from my-rag!")` 占位代码，与项目实际入口（`app.py` / `build_index.py`）无关。建议删除或改为项目 CLI 统一入口。

### [TD-002] FlagEmbedding 版本锁定
`FlagEmbedding<1.3` 是为规避 Python 3.13 兼容性问题的临时约束。待 FlagEmbedding 官方修复后需解除版本上限。

### [TD-003] data/docstore.json 未在目录结构中体现
`INDEX-003` 增量更新机制依赖 `SimpleDocumentStore` 持久化到 `data/docstore.json`，但该文件未在目录结构文档中标注，可能导致误删。

---

## 七、目录结构（当前实际状态）

```
my-rag/
├── .ai/
│   ├── state/
│   │   ├── feature-list.json    # 任务状态机
│   │   └── progress.txt         # 交接棒文档
│   └── prompts/                 # Agent 角色卡片（预留）
├── docs/                        # 知识库文档（不要修改）
│   ├── 01_AI趋势总览.md
│   ├── 02_PM转型路径.md
│   ├── 03_AI产品设计方法论.md
│   ├── 04_核心技能与学习路径.md
│   ├── 05_实战案例与面试指南.md
│   ├── architecture.md          # 本文件
│   └── intent-routing-design.md # 路由设计文档
├── src/                         # 核心逻辑模块（INFRA-002 创建）
│   ├── __init__.py
│   ├── config.py                # 配置加载
│   ├── indexer.py               # 索引构建
│   ├── engine.py                # 查询引擎
│   ├── router_config.py         # 路由器配置
│   └── prompts.py               # 动态 Prompt
├── eval/                        # 评估体系（EVAL-001 创建）
│   ├── eval_dataset.json        # 25 题评估集
│   ├── run_eval.py              # RAGAS 评估脚本
│   └── reports/                 # 评估报告
│       ├── baseline_report.json
│       └── latest_report.json
├── data/
│   ├── chroma/                  # ChromaDB 向量数据（自动生成）
│   └── docstore.json            # SimpleDocumentStore 增量 hash 记录（自动生成）
├── app.py                       # Chainlit 入口（薄层）
├── build_index.py               # 索引构建入口（薄层）
├── init.sh                      # 幂等性启动脚本
├── .env                         # 运行时配置（不提交 git）
├── .env.example                 # 配置模板
├── pyproject.toml               # Python 依赖
├── AGENT.md                     # AI 协作路由表
├── main.py                      # 占位文件（TD-001，待清理）
└── README.md                    # 快速上手指南
```

# 系统架构文档
> my-rag · RAG 系统优化工程
> 版本：1.2（含 Phase 8 意图路由 + docs 目录重构）
> 最后更新：2026-04-10

---

## 一、系统全景图

```mermaid
graph TB
    subgraph USER["用户层"]
        U[用户消息]
    end

    subgraph APP["应用层 · app.py"]
        CL[Chainlit UI]
        SESSION[cl.user_session\n对话历史管理]
    end

    subgraph INTENT_LAYER["意图路由层 · src/intent.py（Phase 8 新增）"]
        IC[IntentClassifier\nclassify_intent\n约 100-200ms]
    end

    subgraph KNOWLEDGE_PATH["知识库路径（KNOWLEDGE）"]
        subgraph QUERY_LAYER["查询优化层 · src/engine.py"]
            QR[HyDEQueryTransform\n假设文档变换]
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
            LLM_RAG[OpenAILike LLM\ndeepseek-v3-friday]
        end
    end

    subgraph CHITCHAT_PATH["闲聊路径（CHITCHAT）· app.py"]
        HIST[chat_history\n轻量对话历史\n最多 10 轮]
        LLM_CHAT[OpenAILike LLM\nCHITCHAT_SYSTEM_PROMPT\n直接回答]
    end

    subgraph INDEX_LAYER["索引层 · src/indexer.py（离线）"]
        DOCS[docs/knowledge/ 知识库文档\n5篇 Markdown]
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
        TEST_INTENT[test_intent.py\n意图路由端到端测试\n14个用例]
    end

    U --> CL
    CL --> SESSION
    SESSION --> IC

    IC -->|KNOWLEDGE\n专业问题 / 边界模糊 / 默认| QR
    IC -->|CHITCHAT\n打招呼 / 寒暄 / 完全无关| HIST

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
    PROMPT --> LLM_RAG
    LLM_RAG -->|流式输出 + 来源引用| CL

    HIST --> LLM_CHAT
    LLM_CHAT -->|流式输出| CL

    LLM_RAG -.->|写入| HIST
    LLM_CHAT -.->|写入| HIST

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
    TEST_INTENT -.->|验证| IC
```

---

## 二、数据流详解

### 2.1 索引构建流（离线，build_index.py 触发）

```mermaid
sequenceDiagram
    participant D as docs/knowledge/ 文档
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
    participant IC as IntentClassifier
    participant QR as HyDE 变换
    participant RT as RouterQueryEngine
    participant VR as 向量检索
    participant BM as BM25 检索
    participant AM as AutoMerging
    participant RR as BGE Reranker
    participant LM as LLM

    U->>CL: 输入消息
    CL->>IC: 原始消息（串行，约 100-200ms）
    IC-->>CL: KNOWLEDGE 或 CHITCHAT

    alt CHITCHAT 路径
        CL->>LM: CHITCHAT_SYSTEM_PROMPT + chat_history + 消息
        LM-->>CL: 流式直接回答
    else KNOWLEDGE 路径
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
        LM-->>CL: 流式生成回答 + 来源引用
    end

    CL->>CL: 写入 chat_history（两条路径均写入）
    CL-->>U: 逐 token 显示
```

---

## 三、模块职责说明

### app.py（薄入口）
Chainlit 事件处理层，负责：
- `on_chat_start`：初始化每个 session 的 `ChatEngine` 实例、`LLM` 实例、`chat_history` 列表
- `on_message`：意图路由分发 → 调用 `_handle_chitchat` 或 `_handle_knowledge` → 写入 `chat_history`
- 流式输出：两条路径均通过 `cl.Message.stream_token` 逐 token 输出

### src/intent.py（Phase 8 新增）
意图分类器，对外暴露 `classify_intent(message, llm, fallback="KNOWLEDGE")` 异步函数。

核心设计：
- **保守策略**：只有明确闲聊才返回 `CHITCHAT`，边界模糊一律返回 `KNOWLEDGE`
- **异常降级**：任何异常（超时、网络、解析错误）均静默降级为 `fallback`，不向上抛出
- **响应容错**：取返回内容第一个单词，大小写不敏感，匹配失败降级

### src/config.py
从 `.env` 文件加载所有配置项，提供全局 `settings` 单例。所有其他模块通过 `from src.config import settings` 获取配置，禁止直接读取环境变量。

关键配置项：`API_KEY`、`API_BASE_URL`、`LLM_MODEL`、`EMBED_MODEL`、`TOP_K`、`SIMILARITY_CUTOFF`、`INTENT_CLASSIFY_ENABLED`、`CHITCHAT_SYSTEM_PROMPT`

### src/indexer.py
负责知识库的构建和维护，对外暴露 `build_index(dry_run=False)` 函数。读取目录为 `settings.DOCS_DIR`（当前为 `./docs/knowledge`，仅含知识库原始文档，工程文档不在此目录）。

核心职责：
- 增量检测：通过 SimpleDocumentStore 的 hash 比对，跳过未变更文档
- 分层切分：HierarchicalNodeParser 生成父子节点（1024/256 token）
- 元数据注入：为每个节点注入 `doc_type`、`section`、`doc_title`、`parent_id`
- 双集合存储：子节点存 `pm_knowledge_child`，父节点存 `pm_knowledge_parent`

### src/engine.py
负责查询引擎的构建，对外暴露 `build_chat_engine()` 函数（多轮对话核心入口）。

核心职责：
- 混合检索：VectorRetriever + BM25Retriever → QueryFusionRetriever (RRF)
- 自动合并：AutoMergingRetriever 将子节点检索结果合并为父节点上下文
- 查询变换：HyDEQueryTransform 生成假设答案向量
- 后处理链：SimilarityPostprocessor → FlagEmbeddingReranker（继承 BaseNodePostprocessor）→ LongContextReorder
- 路由引擎：RouterQueryEngine 按 doc_type 路由到子引擎
- 多轮对话：CondensePlusContextChatEngine 包装路由引擎，每个 Chainlit session 独立实例

### src/router_config.py
定义 5 个 QueryEngineTool，每个对应一个 doc_type 的子引擎，附带自然语言描述供路由器判断。

doc_type 映射：`trend` / `career` / `methodology` / `skills` / `interview`

### src/prompts.py
定义差异化的 Prompt 片段，按 doc_type 动态注入到 LLM 的 System Prompt 中。

### eval/run_eval.py
RAGAS 评估脚本，支持三种运行模式：默认全量评估、`--subset <doc_type>` 子集评估、`--compare` 对比两份报告。

### eval/test_intent.py（Phase 8 新增）
意图路由端到端测试脚本，3 个 Suite 共 14 个用例，覆盖分类器单元测试、配置项验证、路由逻辑集成测试。运行：`uv run python eval/test_intent.py`。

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
| Reranker 接口 | 继承 BaseNodePostprocessor | 鸭子类型 | LlamaIndex 异步路径要求严格接口，鸭子类型导致 AttributeError |
| 意图路由方案 | 入口分流（LLM 分类器） | 检索后置信度降级 | RRF 分数量纲不适合设阈值；入口分流检索链完全不动 |
| 意图路由策略 | 保守（边界模糊走 KNOWLEDGE） | 激进（不确定走 CHITCHAT） | 误判代价不对称：漏掉专业内容 >> 多一次检索 |
| 知识库文档目录 | docs/knowledge/（独立子目录） | docs/（与工程文档混放） | 防止 architecture.md 等工程文档被误向量化进知识库 |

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
`INDEX-003` 增量更新机制依赖 `SimpleDocumentStore` 持久化到 `data/docstore.json`，但该文件未在 `.gitignore` 中明确标注，可能被误删或误提交。

### [TD-004] init.sh 端口检查 bug（多 PID 场景）
`lsof -ti tcp:8000` 在端口被多个进程占用时返回多行 PID，赋值给 `PORT_PID` 后变量名含换行符，导致 `PORT_CMD` 变量名解析失败（`unbound variable`）。临时绕过方案：直接用 `lsof -ti tcp:8000 | xargs kill -9` 清理端口后再启动。修复方案：改用 `PORT_PID=$(lsof -ti tcp:8000 | head -1)` 只取第一个 PID。

### [TD-005] 意图分类器串行调用增加首 token 延迟
当前意图分类器采用串行调用（先分类 100-200ms，再检索），会增加用户感知的首 token 延迟。后续可升级为异步并行（分类和 HyDE 预热同时发起），但需要处理分类结果决定是否使用预热结果的逻辑。

---

## 七、目录结构（当前实际状态）

```
my-rag/
├── .ai/
│   ├── state/
│   │   ├── feature-list.json    # 任务状态机（23个任务，全部 completed）
│   │   ├── progress.txt         # 交接棒文档
│   │   └── issues.json          # 缺陷池
│   └── prompts/                 # Agent 角色卡片（预留）
├── docs/
│   ├── knowledge/               # ⚠️ 知识库原始文档（DOCS_DIR 指向此处，不要混入工程文档）
│   │   ├── 01_AI趋势总览.md
│   │   ├── 02_PM转型路径.md
│   │   ├── 03_AI产品设计方法论.md
│   │   ├── 04_核心技能与学习路径.md
│   │   └── 05_实战案例与面试指南.md
│   ├── architecture.md          # 本文件（工程文档，不被索引）
│   └── intent-routing-design.md # 意图路由设计文档（工程文档，不被索引）
├── src/                         # 核心逻辑模块
│   ├── __init__.py
│   ├── config.py                # 配置加载（含 INTENT_CLASSIFY_ENABLED）
│   ├── indexer.py               # 索引构建
│   ├── engine.py                # 查询引擎（含 BGE Reranker、ChatEngine）
│   ├── router_config.py         # 路由器配置（5个 doc_type 子引擎）
│   ├── prompts.py               # 动态 Prompt 片段
│   └── intent.py                # 意图分类器（Phase 8 新增）
├── eval/                        # 评估体系
│   ├── eval_dataset.json        # 25 题评估集
│   ├── run_eval.py              # RAGAS 评估脚本（支持 --subset / --compare）
│   ├── test_intent.py           # 意图路由端到端测试（Phase 8 新增）
│   └── reports/
│       ├── baseline_report.json
│       └── latest_report.json
├── data/
│   ├── chroma/                  # ChromaDB 向量数据（自动生成，勿手动修改）
│   └── docstore.json            # 增量更新 hash 记录（自动生成，勿删除）
├── app.py                       # Chainlit 入口（含意图路由分发逻辑）
├── build_index.py               # 索引构建入口
├── init.sh                      # 幂等性启动脚本（TD-004：端口检查有 bug）
├── main.py                      # 占位文件（TD-001，待清理）
├── .env                         # 运行时配置（不提交 git）
├── .env.example                 # 配置模板
├── pyproject.toml               # Python 依赖
├── AGENT.md                     # AI 协作路由表
└── README.md                    # 快速上手指南
```

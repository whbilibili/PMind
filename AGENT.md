# 🤖 AI 协作工程空间全局路由 (Agent Manifest)
> my-rag · RAG 系统优化工程
> 最后更新：2026-04-10

---

## 📌 核心准则

本仓库受 AI 自动化工作流驱动。**任何 Agent 在尝试读取全局上下文前，必须先查阅此路由表。**

- 每次开始新 Session，先读 `progress.txt` 了解当前卡点，再读 `feature-list.json` 锁定任务
- 完成一个 Task 后，立即将其 `status` 改为 `"completed"`，再开始下一个
- 任何架构级决策变更，必须同步更新 `docs/architecture.md` 和本文件

---

## 📂 索引目录树 (Index)

### 1. 状态与上下文 (State & Context) — ⚠️ 动态更新

| 文件 | 说明 | 读取时机 |
|------|------|----------|
| `@.ai/state/feature-list.json` | **【核心】任务流转状态机**。包含所有优化任务的 ID、描述、依赖、验收标准和当前状态 | 执行具体开发任务时**必须且仅需**读取此文件锁定的单个 Task |
| `@.ai/state/progress.txt` | **【核心】短期记忆**。记录当前卡点、非共识决策、已知死胡同和下一步行动指令 | 每次新 Session 启动时**第一个**读取 |

### 2. 项目文档 (Documentation) — 📖 静态查阅

| 文件 | 说明 | 读取时机 |
|------|------|----------|
| `@docs/architecture.md` | 系统架构图（Mermaid）与核心模块职责描述 | 了解全局模块依赖时查阅；架构变更时必须更新 |
| `@docs/intent-routing-design.md` | 意图路由功能设计方案（已实现，INTENT-001~004 全部完成） | 了解意图路由设计背景时查阅 |
| `@docs/knowledge/` | **知识库原始文档目录**（DOCS_DIR 指向此处）。⚠️ 只放需要被向量化的文档，工程文档放 docs/ 根目录 | 新增知识库文档时放入此目录，然后运行 build_index.py |
| `@README.md` | 项目快速上手指南，包含启动命令和常见问题 | 环境搭建时查阅 |

### 3. 核心源码 (Source Code) — 💻 按需修改

| 文件/目录 | 说明 | 当前状态 |
|-----------|------|----------|
| `app.py` | Chainlit 对话界面入口，包含 on_chat_start / on_message 处理器 | ✅ 已完成（薄入口，多轮对话 + 流式输出） |
| `build_index.py` | 向量索引构建入口，读取 docs/ 并写入 ChromaDB | ✅ 已完成（薄入口） |
| `src/config.py` | 配置加载模块，从 .env 读取所有配置项 | ✅ 已完成 |
| `src/indexer.py` | 索引构建逻辑，包含分层切分、元数据注入、增量更新 | ✅ 已完成 |
| `src/engine.py` | 查询引擎加载，包含混合检索、Reranker、路由器、ChatEngine | ✅ 已完成（含 POSTRET-003 缺陷修复） |
| `src/prompts.py` | 动态 Prompt 片段，按 doc_type 差异化注入 | ✅ 已完成 |
| `src/intent.py` | 意图分类器，`classify_intent()` 异步函数，异常自动降级为 KNOWLEDGE | ✅ 已完成（INTENT-001） |
| `docs/knowledge/` | 知识库原始文档目录（5 篇 Markdown，DOCS_DIR 指向此处，不要修改） | ✅ 稳定 |
| `eval/eval_dataset.json` | 25 题评估集，手工编写 | ✅ 已完成 |
| `eval/run_eval.py` | RAGAS 评估脚本，支持 baseline/compare 模式 | ✅ 已完成 |
| `eval/test_intent.py` | 意图路由端到端测试，3 Suite 共 14 个用例，全部通过 | ✅ 已完成（INTENT-004） |
| `eval/reports/` | 评估报告存储目录 | ✅ 已创建 |
| `data/chroma/` | ChromaDB 向量数据（自动生成，不要手动修改） | ✅ 稳定 |

### 4. 环境配置 (Environment) — 🔧 初始化相关

| 文件 | 说明 | 读取时机 |
|------|------|----------|
| `init.sh` | **幂等性启动脚本**，支持 `--rebuild-index` 和 `--no-start` 参数 | 每次恢复开发环境时运行 |
| `.env` | 运行时配置（API_KEY 等），**不提交 git** | 由 init.sh 自动生成，手动填写 API_KEY |
| `.env.example` | 配置模板（待 INFRA-001 创建） | 参考配置项时查阅 |
| `pyproject.toml` | Python 依赖声明 | 新增依赖时修改 |
| `uv.lock` | 依赖锁定文件（自动生成，不要手动修改） | 不需要手动操作 |

---

## 🗺️ 任务依赖图

```
INFRA-001 (配置抽离)
    └── INFRA-002 (模块化重构)
            ├── INDEX-001 (分层索引)
            │       ├── INDEX-002 (元数据注入)
            │       ├── INDEX-003 (增量更新)
            │       └── RETRIEVAL-002 (AutoMerging)
            ├── RETRIEVAL-001 (混合检索)
            │       └── POSTRET-001 (BGE Reranker)
            │               └── POSTRET-002 (LongContextReorder)
            ├── RETRIEVAL-003 (路由引擎) ← 依赖 INDEX-002
            │       └── GEN-003 (动态Prompt)
            ├── QUERY-001 (HyDE查询变换)
            ├── QUERY-002 (阈值调整) ← 依赖 INFRA-001
            ├── GEN-001 (多轮对话)
            └── GEN-002 (流式输出)

EVAL-001 (评估集)
    └── EVAL-002 (RAGAS评估)
            └── EVAL-003 (对比模式)

INTENT-001 (意图分类器) ← 新增，见 docs/intent-routing-design.md
    └── INTENT-002 (配置项)
            └── INTENT-003 (app.py 接入路由)
                    └── INTENT-004 (端到端测试)
```

---

## 🔐 角色访问控制 (RBAC)

**如果你的角色是 [编码执行者 / Coding Agent]**：
- 禁止索引 `docs/knowledge/` 目录下的知识库文档（01_AI趋势总览.md 等），除非 feature-list.json 中明确要求
- 专注于你当前锁定的 Task ID，不要跨任务修改文件
- 每完成一个 Task，立即更新 `feature-list.json` 中该任务的 `status` 为 `"completed"`
- 遇到卡点，在 `progress.txt` 的 `[Blockers & Solutions]` 中记录，不要静默失败

**如果你的角色是 [架构师 / Architect Agent]**：
- 你有权索引所有文档
- 当你创建了新的规范文档时，必须首先更新本 `AGENT.md` 的索引目录
- 架构决策变更必须同步写入 `docs/architecture.md` 和 `progress.txt` 的 `[Key Decisions]`

---

## 📊 当前进度快照

> 更新时间：2026-04-10

| Phase | 任务数 | 已完成 | 进行中 | 待开始 |
|-------|--------|--------|--------|--------|
| Phase 1: 基础设施重构 | 2 | 2 | 0 | 0 |
| Phase 2: 索引层优化 | 3 | 3 | 0 | 0 |
| Phase 3: 检索层优化 | 3 | 3 | 0 | 0 |
| Phase 4: 查询优化 | 2 | 2 | 0 | 0 |
| Phase 5: 检索后优化 | 3 | 3 | 0 | 0 |
| Phase 6: 生成层优化 | 3 | 3 | 0 | 0 |
| Phase 7: 评估体系 | 3 | 3 | 0 | 0 |
| Phase 8: 意图路由 | 4 | 4 | 0 | 0 |
| **合计** | **23** | **23** | **0** | **0** |

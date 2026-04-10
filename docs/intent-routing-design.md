# 意图路由设计方案
> my-rag · 功能扩展：知识库问答 + 闲聊融合
> 版本：1.0（待实现）
> 最后更新：2026-04-10

---

## 一、背景与问题

### 1.1 需求来源

当前系统是一个纯专业问答知识库，用户每一条消息都强制走完整 RAG 检索链。需求是在保留专业问答能力的同时，支持日常闲聊（打招呼、寒暄、通用问题等），提升使用体验。

### 1.2 当前架构的问题

现有 `CondensePlusContextChatEngine` 对每条消息都执行完整检索链：

```
用户消息 → 向量检索 → BM25 → RRF 融合 → AutoMerging → BGE Reranker → LLM 生成
```

这在专业问答场景下是正确的，但对闲聊类消息产生两个问题：

**问题一：检索结果为噪声。** 用户说"你好"，系统仍然去向量库搜索，召回低相关节点，LLM 拿到噪声 context 反而回答变差。

**问题二：System Prompt 冲突。** 当前 System Prompt 要求"只基于知识库内容回答"，导致闲聊时 LLM 也会说"知识库中没有相关信息"，体验割裂。

### 1.3 市面上的主流解法对比

| 方案 | 原理 | 代表产品 | 适合本系统？ |
|---|---|---|---|
| **意图路由** | 检索前加分类，分流到不同处理链 | 钉钉知识库、飞书知识问答 | ✅ 推荐 |
| **检索置信度降级** | 检索后判断相关度，低于阈值切换到通用回答 | Perplexity、Coze | ⚠️ 不适合（本系统用 RRF 分数，阈值难设） |
| **统一 Prompt 控制** | 只改 System Prompt，让 LLM 自行判断 | 简单 GPTs | ❌ 不适合（边界感弱，容易幻觉） |

### 1.4 设计原则

> **检索链完全不动，只在入口加分流开关。**

- 专业问题**优先走知识库**，边界模糊的问题默认走知识库
- 只有明确是闲聊/寒暄/与领域完全无关时，才走直答路径
- 分类器失败时，降级为知识库路径，不影响主流程

---

## 二、整体架构

### 2.1 架构图

```mermaid
graph TB
    U[用户消息] --> IC

    subgraph NEW["新增层 · src/intent.py"]
        IC[IntentClassifier\n意图分类器\n约 100-200ms]
    end

    IC -->|KNOWLEDGE\n专业问题 / 边界模糊 / 默认| RAG
    IC -->|CHITCHAT\n打招呼 / 寒暄 / 完全无关| DIRECT

    subgraph EXISTING["现有层（不改动）· src/engine.py"]
        RAG[CondensePlusContextChatEngine\n完整 RAG 检索链]
    end

    subgraph NEWPATH["新增路径 · app.py"]
        DIRECT[LLM Direct Reply\n跳过检索，携带对话历史]
    end

    RAG --> R1[带来源引用的专业回答]
    DIRECT --> R2[自然的闲聊回复]
```

### 2.2 意图分类

只分两类，不做细粒度分类：

| 分类 | 触发条件 | 示例 |
|---|---|---|
| `KNOWLEDGE` | 专业问题、边界模糊问题、**默认** | "RAG 怎么选型"、"帮我总结一下"、"你能做什么" |
| `CHITCHAT` | 明确的寒暄、打招呼、与 AI/PM 领域**完全无关**的问题 | "你好"、"今天天气怎么样"、"帮我写首诗" |

**保守策略的核心**：误判代价不对称。把专业问题误判为闲聊会导致答案质量严重下降；把闲聊误判为专业问题只是多了一次检索，影响极小。因此宁可多走一次检索，也不漏掉专业内容。

---

## 三、核心模块设计

### 3.1 意图分类器（`src/intent.py`）

**分类 Prompt：**

```
你是一个意图分类器。判断用户消息是否需要查询专业知识库。

知识库内容范围：AI技术趋势、产品经理转型、AI产品设计方法论、技能学习路径、面试准备。

规则：
- 只有明确是【闲聊/寒暄/与上述领域完全无关】时，才回答 CHITCHAT
- 其他所有情况（包括不确定的），一律回答 KNOWLEDGE
- 只输出一个单词：KNOWLEDGE 或 CHITCHAT，不要有任何其他内容

用户消息：{message}
```

**对外接口：**

```python
async def classify_intent(
    message: str,
    llm,
    fallback: str = "KNOWLEDGE"
) -> Literal["KNOWLEDGE", "CHITCHAT"]
```

- 调用失败（超时、网络异常）时，返回 `fallback`（默认 `"KNOWLEDGE"`），保证主流程不中断
- 响应解析容错：只取返回内容的第一个单词，大小写不敏感

### 3.2 闲聊路径的 System Prompt

闲聊路径使用独立的 System Prompt，与知识库路径区分：

```
你是一位 AI 产品顾问助手，性格友好、专业。

你的专业领域是：AI技术趋势、产品经理转型、AI产品设计方法论、技能学习路径、面试准备。

当用户进行日常闲聊时，自然地回应，并在合适时机引导用户提出专业问题。
不要强行把每句话都往专业领域引，保持对话的自然流畅。
```

### 3.3 对话历史管理

闲聊路径跳过了 `CondensePlusContextChatEngine`，但需要携带对话历史，否则追问会失效。

解决方案：在 `cl.user_session` 中额外维护一份**轻量对话历史列表**，两条路径都写入，闲聊路径读取此历史构建 messages：

```python
# cl.user_session 中维护的结构
chat_history: List[dict] = [
    {"role": "user",      "content": "你好"},
    {"role": "assistant", "content": "你好！有什么可以帮你的？"},
    {"role": "user",      "content": "RAG 和 Fine-tuning 怎么选？"},
    {"role": "assistant", "content": "...（知识库回答）..."},
]
```

- 最多保留最近 **10 轮**（与 `ChatMemoryBuffer` 的 `token_limit=4096` 对齐）
- 知识库路径继续使用 `ChatMemoryBuffer`（不改动），轻量历史作为补充
- 两条路径的回答都写入轻量历史，保证跨路径的上下文连贯

### 3.4 性能方案

分类器是一次额外的 LLM 调用，会增加约 100-200ms 延迟。初版采用**串行调用**（先分类再检索），实现简单，延迟可接受。后续如有性能需求，可升级为**异步并行**（分类和检索预热同时发起）。

---

## 四、文件改动清单

改动范围刻意控制到最小，`src/engine.py` 的检索链**完全不动**。

### 新增文件

| 文件 | 行数（估） | 职责 |
|---|---|---|
| `src/intent.py` | ~60 行 | 意图分类器完整实现 |
| `eval/test_intent.py` | ~50 行 | 意图分类端到端测试 |

### 修改文件

| 文件 | 改动量 | 改动内容 |
|---|---|---|
| `app.py` | ~30 行 | `on_message` 接入意图路由，实现闲聊直答路径，维护轻量对话历史 |
| `src/config.py` | ~5 行 | 新增 `CHITCHAT_SYSTEM_PROMPT`、`INTENT_CLASSIFY_ENABLED` 配置项 |
| `.env.example` | ~3 行 | 新增对应配置项说明 |

### 不改动文件

- `src/engine.py` — 检索链完全不动
- `src/prompts.py` — Prompt 片段不变
- `src/indexer.py` — 索引构建不变
- `build_index.py` — 入口不变

---

## 五、边界情况处理

| 场景 | 处理方式 |
|---|---|
| 分类器调用失败（超时/网络异常） | 降级为 `KNOWLEDGE`，走知识库，主流程不中断 |
| 用户问"你能做什么" | 分类为 `KNOWLEDGE`，检索结果为空时 LLM 根据 System Prompt 介绍能力范围 |
| 用户问"刚才你说的第二点" | 分类为 `KNOWLEDGE`，Condense 步骤结合历史压缩为完整问题再检索 |
| 用户说"帮我写一封邮件" | 分类为 `CHITCHAT`，LLM 直接回答，末尾可引导"如果是 AI 相关的邮件，我可以结合知识库给你更专业的建议" |
| `INTENT_CLASSIFY_ENABLED=false` | 跳过分类，所有消息走知识库路径（调试/回退模式） |
| 分类返回非预期内容 | 容错解析，取第一个单词匹配，匹配失败降级为 `KNOWLEDGE` |

---

## 六、任务拆解

以下任务可直接追加到 `.ai/state/feature-list.json`：

### INTENT-001：新增意图分类器

- **文件**：`src/intent.py`
- **优先级**：1-High
- **依赖**：无
- **验收标准**：
  - `classify_intent("你好", llm)` 返回 `"CHITCHAT"`
  - `classify_intent("RAG和Fine-tuning怎么选", llm)` 返回 `"KNOWLEDGE"`
  - `classify_intent("帮我总结AI趋势", llm)` 返回 `"KNOWLEDGE"`（边界模糊默认知识库）
  - 分类器抛出异常时返回 `"KNOWLEDGE"` 而非崩溃
- **验证命令**：`uv run python -c "from src.intent import classify_intent; print('模块导入成功')"`

### INTENT-002：新增配置项

- **文件**：`src/config.py`、`.env.example`
- **优先级**：1-High
- **依赖**：无
- **验收标准**：
  - `settings.INTENT_CLASSIFY_ENABLED` 默认为 `True`，可通过 `.env` 设为 `false` 关闭
  - `settings.CHITCHAT_SYSTEM_PROMPT` 有合理默认值，可通过 `.env` 覆盖
- **验证命令**：`uv run python -c "from src.config import settings; assert hasattr(settings, 'INTENT_CLASSIFY_ENABLED'); print('配置项验证通过')"`

### INTENT-003：改造 app.py 接入意图路由

- **文件**：`app.py`
- **优先级**：1-High
- **依赖**：INTENT-001、INTENT-002
- **验收标准**：
  - 发送"你好"，回复自然，不出现"知识库中没有相关信息"
  - 发送"RAG怎么选型"，回复包含来源引用
  - 发送"刚才说的第二点展开讲讲"，能正确理解上下文（跨路径历史连贯）
  - `INTENT_CLASSIFY_ENABLED=false` 时，所有消息走知识库路径
- **验证命令**：手动测试上述四个场景

### INTENT-004：端到端测试

- **文件**：`eval/test_intent.py`
- **优先级**：2-Medium
- **依赖**：INTENT-001、INTENT-002、INTENT-003
- **验收标准**：
  - 覆盖专业问题走检索、闲聊走直答、分类器失败降级三个场景
  - 测试脚本可独立运行，输出 PASS/FAIL 结论
- **验证命令**：`uv run python eval/test_intent.py`

---

## 七、明确不做的事项

以下内容**不在本方案范围内**，避免过度设计：

- 不做意图的细粒度分类（不区分"技能类"/"趋势类"等子意图，那是 `RouterQueryEngine` 的职责，已有）
- 不做闲聊的个性化（不给助手起名字、设定人格，保持专业顾问定位）
- 不做闲聊历史的持久化（页面刷新后历史清空，与知识库路径行为一致）
- 不改 `src/engine.py` 的任何检索逻辑
- 不做异步并行优化（初版串行即可，后续按需升级）

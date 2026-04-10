"""
src/config.py
配置加载单例模块，从 .env 文件读取所有配置项。

使用方式：
    from src.config import settings
    print(settings.API_KEY)
    print(settings.TOP_K)
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env（幂等，多次调用无副作用）
load_dotenv()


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


@dataclass
class Settings:
    """RAG 系统全局配置，从环境变量加载"""

    # ── API 配置（必填）────────────────────────────────────────
    API_BASE_URL: str = field(default_factory=lambda: _require_env("API_BASE_URL"))
    API_KEY: str = field(default_factory=lambda: _require_env("API_KEY"))

    # ── 模型配置 ───────────────────────────────────────────────
    LLM_MODEL: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "deepseek-v3-friday"))
    EMBED_MODEL: str = field(default_factory=lambda: os.getenv("EMBED_MODEL", "text-embedding-3-small"))

    # ── 检索配置 ───────────────────────────────────────────────
    TOP_K: int = field(default_factory=lambda: int(os.getenv("TOP_K", "6")))
    MIN_SCORE: float = field(default_factory=lambda: float(os.getenv("MIN_SCORE", "0.3")))
    # SIMILARITY_CUTOFF：向量相似度过滤阈值，低于此值的节点被丢弃。
    # 默认 0.5（比旧版 MIN_SCORE=0.3 更严格），可通过 .env 覆盖。
    # 注意：仅对向量检索分数有效，RRF 融合分数（约 0-0.016）不受此约束。
    SIMILARITY_CUTOFF: float = field(default_factory=lambda: float(os.getenv("SIMILARITY_CUTOFF", "0.5")))

    # ── 路径配置 ───────────────────────────────────────────────
    DOCS_DIR: str = field(default_factory=lambda: os.getenv("DOCS_DIR", "./docs"))
    CHROMA_DIR: str = field(default_factory=lambda: os.getenv("CHROMA_DIR", "./data/chroma"))
    COLLECTION_NAME: str = field(default_factory=lambda: os.getenv("COLLECTION_NAME", "pm_knowledge"))

    # ── 系统提示词 ─────────────────────────────────────────────
    SYSTEM_PROMPT: str = field(default_factory=lambda: os.getenv(
        "SYSTEM_PROMPT",
        """你是一位专业的AI产品顾问，专注于帮助产品经理理解AI趋势、掌握AI产品设计方法论、规划职业转型路径。

你的回答基于提供的知识库内容。请遵循以下原则：

1. **准确性优先**：只基于知识库中的内容回答，不要编造信息
2. **结构清晰**：使用适当的标题和列表组织回答
3. **实用导向**：给出具体可操作的建议，而不是泛泛而谈
4. **诚实透明**：如果知识库中没有相关信息，直接说明，不要猜测

如果用户的问题超出知识库范围，请诚实告知，并建议用户查阅其他资料。"""
    ))

    # ── 意图路由配置（Phase 8）────────────────────────────────
    # 是否启用意图分类器。设为 false 时所有消息直接走知识库路径（调试/回退模式）。
    INTENT_CLASSIFY_ENABLED: bool = field(
        default_factory=lambda: os.getenv("INTENT_CLASSIFY_ENABLED", "true").lower() not in ("false", "0", "no")
    )

    # 闲聊路径使用的 System Prompt，与知识库路径的 SYSTEM_PROMPT 区分。
    # 定位：友好专业的 AI 产品顾问助手，自然回应闲聊，适时引导专业问题。
    CHITCHAT_SYSTEM_PROMPT: str = field(default_factory=lambda: os.getenv(
        "CHITCHAT_SYSTEM_PROMPT",
        """你是一位 AI 产品顾问助手，性格友好、专业。

你的专业领域是：AI技术趋势、产品经理转型、AI产品设计方法论、技能学习路径、面试准备。

当用户进行日常闲聊时，自然地回应，并在合适时机引导用户提出专业问题。
不要强行把每句话都往专业领域引，保持对话的自然流畅。"""
    ))


# ── 全局单例（模块级别，进程内只初始化一次）──────────────────
settings = Settings()

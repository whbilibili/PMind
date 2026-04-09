"""
src/router_config.py
RouterQueryEngine 的子引擎配置模块。

定义 5 个 doc_type 对应的 QueryEngineTool，供 RouterQueryEngine 路由决策使用。
每个 Tool 附带自然语言描述，LLM 路由器根据描述判断用户问题应路由到哪个子引擎。

doc_type 映射（与 INDEX-002 一致）：
    01_AI趋势总览.md       → trend
    02_PM转型路径.md       → career
    03_AI产品设计方法论.md  → methodology
    04_核心技能与学习路径.md → skills
    05_实战案例与面试指南.md → interview

对外接口：
    build_per_doctype_engines(index, llm, top_k) -> dict[str, BaseQueryEngine]
        为每个 doc_type 构建独立的 RetrieverQueryEngine（带 metadata 过滤）
    build_query_engine_tools(engines) -> list[QueryEngineTool]
        将引擎字典转换为 RouterQueryEngine 所需的 QueryEngineTool 列表
"""

from typing import Dict

from llama_index.core import VectorStoreIndex
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.tools import QueryEngineTool
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters, FilterOperator
from llama_index.llms.openai_like import OpenAILike

from src.config import settings

# ── 5 个子引擎的自然语言描述 ──────────────────────────────────────────────────
# 描述越精准，路由器的判断越准确。
# 格式：简短的"适用场景"描述，让 LLM 路由器能快速判断。
TOOL_CONFIGS: Dict[str, Dict[str, str]] = {
    "trend": {
        "name": "trend_engine",
        "description": (
            "适用于查询 AI 技术趋势、大模型发展动态、行业现状与未来预测相关的问题。"
            "例如：AI 技术的最新进展、大模型的发展趋势、AI 对各行业的影响、"
            "生成式 AI 的应用场景、AI 技术演进路线图等。"
        ),
        "doc_type": "trend",
    },
    "career": {
        "name": "career_engine",
        "description": (
            "适用于查询产品经理（PM）职业转型、AI 时代 PM 的职业发展路径、"
            "转型策略与规划相关的问题。"
            "例如：PM 如何转型 AI 方向、AI PM 的职业发展阶段、"
            "传统 PM 与 AI PM 的区别、职业规划建议等。"
        ),
        "doc_type": "career",
    },
    "methodology": {
        "name": "methodology_engine",
        "description": (
            "适用于查询 AI 产品设计方法论、产品设计框架、需求分析方法、"
            "AI 功能设计原则与最佳实践相关的问题。"
            "例如：如何设计 AI 产品、AI 功能的评估体系、"
            "人机协作设计原则、AI 产品的迭代方法论、RAG 系统设计等。"
        ),
        "doc_type": "methodology",
    },
    "skills": {
        "name": "skills_engine",
        "description": (
            "适用于查询产品经理需要掌握的核心技能、学习路径、工具使用、"
            "能力提升方法相关的问题。"
            "例如：AI PM 需要学哪些技能、如何学习提示词工程、"
            "数据分析能力如何提升、推荐的学习资源和工具等。"
        ),
        "doc_type": "skills",
    },
    "interview": {
        "name": "interview_engine",
        "description": (
            "适用于查询 AI 产品经理面试技巧、面试题解答、实战案例分析、"
            "面试准备策略相关的问题。"
            "例如：AI PM 面试常见问题、如何回答 RAG 与 Fine-tuning 的选择、"
            "面试中如何展示 AI 产品经验、案例分析框架等。"
        ),
        "doc_type": "interview",
    },
}


def build_per_doctype_engines(
    index: VectorStoreIndex,
    llm: OpenAILike,
    top_k: int = 6,
    similarity_cutoff: float = None,
) -> Dict[str, RetrieverQueryEngine]:
    """
    为每个 doc_type 构建独立的 RetrieverQueryEngine，使用 metadata 过滤器
    限制检索范围只在对应文档内，并应用 SIMILARITY_CUTOFF 过滤低质量节点。

    Args:
        index: 已加载的 VectorStoreIndex（子节点 collection）
        llm: 已初始化的 LLM 实例
        top_k: 每个子引擎的检索数量
        similarity_cutoff: 向量相似度阈值，低于此值的节点被过滤。
                           None 时使用 settings.SIMILARITY_CUTOFF（默认 0.5）。

    Returns:
        dict[doc_type, RetrieverQueryEngine]
    """
    cutoff = similarity_cutoff if similarity_cutoff is not None else settings.SIMILARITY_CUTOFF
    engines: Dict[str, RetrieverQueryEngine] = {}

    for doc_type, config in TOOL_CONFIGS.items():
        # 构建 metadata 过滤器：只检索 doc_type 匹配的节点
        filters = MetadataFilters(
            filters=[
                MetadataFilter(
                    key="doc_type",
                    value=config["doc_type"],
                    operator=FilterOperator.EQ,
                )
            ]
        )

        retriever = index.as_retriever(
            similarity_top_k=top_k,
            filters=filters,
        )

        # SimilarityPostprocessor：过滤向量相似度低于 cutoff 的节点
        # router 子引擎使用纯向量检索，分数为真实余弦相似度 [0,1]，适合 cutoff 过滤
        similarity_filter = SimilarityPostprocessor(similarity_cutoff=cutoff)

        engine = RetrieverQueryEngine.from_args(
            retriever=retriever,
            llm=llm,
            node_postprocessors=[similarity_filter],
            streaming=False,
            response_mode="compact",
        )
        engines[doc_type] = engine

    return engines


def build_query_engine_tools(
    engines: Dict[str, RetrieverQueryEngine],
) -> list:
    """
    将引擎字典转换为 RouterQueryEngine 所需的 QueryEngineTool 列表。

    Args:
        engines: build_per_doctype_engines() 返回的引擎字典

    Returns:
        list[QueryEngineTool]，顺序与 TOOL_CONFIGS 一致
    """
    tools = []
    for doc_type, config in TOOL_CONFIGS.items():
        if doc_type not in engines:
            continue
        tool = QueryEngineTool.from_defaults(
            query_engine=engines[doc_type],
            name=config["name"],
            description=config["description"],
        )
        tools.append(tool)
    return tools

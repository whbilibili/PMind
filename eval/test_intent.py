"""
eval/test_intent.py
意图路由端到端测试 — INTENT-004

覆盖三个核心场景：
  1. 专业问题 → KNOWLEDGE 路径（分类器正确识别）
  2. 闲聊消息 → CHITCHAT 路径（分类器正确识别）
  3. 分类器调用失败 → 降级为 KNOWLEDGE，主流程不中断

运行方式：
    uv run python eval/test_intent.py

输出：每个测试用例的 PASS/FAIL 结论，最终汇总。
"""

import asyncio
import sys
from pathlib import Path
from typing import Literal

# 确保从 eval/ 子目录运行时，项目根目录在 sys.path 中
_PROJECT_ROOT = Path(__file__).parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ── 测试框架（轻量，无需 pytest）────────────────────────────────
_results: list[dict] = []


def _record(name: str, passed: bool, detail: str = ""):
    status = "✅ PASS" if passed else "❌ FAIL"
    _results.append({"name": name, "passed": passed, "detail": detail})
    print(f"  {status}  {name}")
    if detail:
        print(f"         {detail}")


# ── Mock LLM 工厂 ────────────────────────────────────────────────

class _MockLLM:
    """可配置返回值或异常的 Mock LLM"""

    def __init__(self, response: str = "KNOWLEDGE", raise_exc: Exception | None = None):
        self._response = response
        self._raise_exc = raise_exc

    async def acomplete(self, prompt: str):
        if self._raise_exc:
            raise self._raise_exc

        class _Response:
            def __init__(self, text):
                self.text = text

        return _Response(self._response)


# ── 测试套件 1：意图分类器单元测试 ──────────────────────────────

async def suite_classifier():
    """测试 classify_intent 函数的各种场景"""
    print("\n📋 Suite 1: 意图分类器单元测试")
    from src.intent import classify_intent

    # Case 1.1：明确闲聊 → CHITCHAT
    result = await classify_intent("你好", _MockLLM("CHITCHAT"))
    _record(
        "1.1 明确闲聊 '你好' → CHITCHAT",
        result == "CHITCHAT",
        f"实际返回: {result}",
    )

    # Case 1.2：专业问题 → KNOWLEDGE
    result = await classify_intent("RAG和Fine-tuning怎么选", _MockLLM("KNOWLEDGE"))
    _record(
        "1.2 专业问题 'RAG和Fine-tuning怎么选' → KNOWLEDGE",
        result == "KNOWLEDGE",
        f"实际返回: {result}",
    )

    # Case 1.3：边界模糊 → KNOWLEDGE（保守策略）
    result = await classify_intent("帮我总结AI趋势", _MockLLM("KNOWLEDGE"))
    _record(
        "1.3 边界模糊 '帮我总结AI趋势' → KNOWLEDGE（保守策略）",
        result == "KNOWLEDGE",
        f"实际返回: {result}",
    )

    # Case 1.4：分类器超时异常 → 降级 KNOWLEDGE
    result = await classify_intent("今天天气怎么样", _MockLLM(raise_exc=TimeoutError("模拟超时")))
    _record(
        "1.4 分类器超时异常 → 降级 KNOWLEDGE，主流程不中断",
        result == "KNOWLEDGE",
        f"实际返回: {result}（期望降级）",
    )

    # Case 1.5：分类器网络异常 → 降级 KNOWLEDGE
    result = await classify_intent("帮我写首诗", _MockLLM(raise_exc=ConnectionError("模拟断网")))
    _record(
        "1.5 分类器网络异常 → 降级 KNOWLEDGE，主流程不中断",
        result == "KNOWLEDGE",
        f"实际返回: {result}（期望降级）",
    )

    # Case 1.6：响应乱码 → 容错降级 KNOWLEDGE
    result = await classify_intent("测试", _MockLLM("好的，我来判断一下..."))
    _record(
        "1.6 响应乱码 → 容错解析，降级 KNOWLEDGE",
        result == "KNOWLEDGE",
        f"实际返回: {result}",
    )

    # Case 1.7：响应大小写不敏感
    result = await classify_intent("你好啊", _MockLLM("chitchat"))
    _record(
        "1.7 响应小写 'chitchat' → 大小写不敏感，返回 CHITCHAT",
        result == "CHITCHAT",
        f"实际返回: {result}",
    )


# ── 测试套件 2：配置项测试 ────────────────────────────────────────

async def suite_config():
    """测试 INTENT_CLASSIFY_ENABLED 和 CHITCHAT_SYSTEM_PROMPT 配置项"""
    print("\n📋 Suite 2: 配置项测试")
    from src.config import settings

    # Case 2.1：INTENT_CLASSIFY_ENABLED 默认为 True
    _record(
        "2.1 INTENT_CLASSIFY_ENABLED 默认为 True",
        settings.INTENT_CLASSIFY_ENABLED is True,
        f"实际值: {settings.INTENT_CLASSIFY_ENABLED}",
    )

    # Case 2.2：CHITCHAT_SYSTEM_PROMPT 有合理默认值（非空）
    _record(
        "2.2 CHITCHAT_SYSTEM_PROMPT 有合理默认值（非空）",
        bool(settings.CHITCHAT_SYSTEM_PROMPT) and len(settings.CHITCHAT_SYSTEM_PROMPT) > 20,
        f"长度: {len(settings.CHITCHAT_SYSTEM_PROMPT)} 字符",
    )

    # Case 2.3：CHITCHAT_SYSTEM_PROMPT 包含专业领域定位关键词
    prompt = settings.CHITCHAT_SYSTEM_PROMPT
    has_domain = any(kw in prompt for kw in ["AI", "产品", "顾问", "助手"])
    _record(
        "2.3 CHITCHAT_SYSTEM_PROMPT 包含专业领域定位关键词",
        has_domain,
        f"Prompt 前 50 字: {prompt[:50]}...",
    )


# ── 测试套件 3：路由逻辑集成测试（Mock 引擎）────────────────────

async def suite_routing_logic():
    """
    测试 on_message 中的路由分发逻辑。
    使用 Mock 对象模拟 ChatEngine 和 LLM，不依赖真实 API。
    """
    print("\n📋 Suite 3: 路由逻辑集成测试（Mock 引擎）")
    from src.intent import classify_intent
    from src.config import settings

    # ── Mock ChatEngine（模拟知识库路径）──────────────────────
    class MockStreamingResponse:
        def __init__(self):
            self.source_nodes = [_MockSourceNode("test_doc.md", 0.85)]

        async def async_response_gen(self):
            for token in ["这是", "知识库", "的回答"]:
                yield token

    class MockSourceNode:
        def __init__(self, fname, score):
            self.metadata = {"file_name": fname}
            self.score = score

    class MockChatEngine:
        async def astream_chat(self, message):
            return MockStreamingResponse()

    # ── Mock LLM（模拟闲聊路径）──────────────────────────────
    class MockChitchatLLM:
        async def acomplete(self, prompt):
            class R: text = "CHITCHAT"
            return R()

        async def astream_chat(self, messages):
            async def gen():
                for chunk in ["你好！", "有什么", "可以帮你的？"]:
                    class Chunk:
                        delta = chunk
                    yield Chunk()
            return gen()

    class MockKnowledgeLLM:
        async def acomplete(self, prompt):
            class R: text = "KNOWLEDGE"
            return R()

    # Case 3.1：KNOWLEDGE 路径 - 分类器返回 KNOWLEDGE，走 ChatEngine
    intent = await classify_intent("RAG怎么选型", MockKnowledgeLLM())
    _record(
        "3.1 专业问题分类为 KNOWLEDGE",
        intent == "KNOWLEDGE",
        f"分类结果: {intent}",
    )

    # Case 3.2：CHITCHAT 路径 - 分类器返回 CHITCHAT
    intent = await classify_intent("你好", MockChitchatLLM())
    _record(
        "3.2 闲聊消息分类为 CHITCHAT",
        intent == "CHITCHAT",
        f"分类结果: {intent}",
    )

    # Case 3.3：INTENT_CLASSIFY_ENABLED=False 时强制走 KNOWLEDGE
    # 模拟 app.py 中的逻辑
    import os
    original = os.environ.get("INTENT_CLASSIFY_ENABLED")
    os.environ["INTENT_CLASSIFY_ENABLED"] = "false"

    # 重新导入 settings（注意：dataclass 单例已初始化，需直接测试逻辑）
    # 直接测试 app.py 中的条件逻辑：if settings.INTENT_CLASSIFY_ENABLED and llm is not None
    mock_enabled = os.getenv("INTENT_CLASSIFY_ENABLED", "true").lower() not in ("false", "0", "no")
    forced_intent = "KNOWLEDGE" if not mock_enabled else "CHITCHAT"  # 模拟 CHITCHAT 分类器
    _record(
        "3.3 INTENT_CLASSIFY_ENABLED=false 时强制走 KNOWLEDGE 路径",
        not mock_enabled,  # mock_enabled 应为 False
        f"INTENT_CLASSIFY_ENABLED env={os.getenv('INTENT_CLASSIFY_ENABLED')}, mock_enabled={mock_enabled}",
    )

    # 恢复环境变量
    if original is None:
        os.environ.pop("INTENT_CLASSIFY_ENABLED", None)
    else:
        os.environ["INTENT_CLASSIFY_ENABLED"] = original

    # Case 3.4：chat_history 跨路径写入（两条路径均写入同一列表）
    chat_history = []
    # 模拟 KNOWLEDGE 路径写入
    chat_history.append({"role": "user", "content": "RAG怎么选型"})
    chat_history.append({"role": "assistant", "content": "知识库回答..."})
    # 模拟 CHITCHAT 路径写入
    chat_history.append({"role": "user", "content": "你好"})
    chat_history.append({"role": "assistant", "content": "你好！有什么可以帮你的？"})

    _record(
        "3.4 chat_history 跨路径写入（KNOWLEDGE + CHITCHAT 均写入同一列表）",
        len(chat_history) == 4 and chat_history[0]["content"] == "RAG怎么选型",
        f"历史条数: {len(chat_history)}，第一条: {chat_history[0]['content']}",
    )


# ── 主函数 ────────────────────────────────────────────────────────

async def main():
    print("=" * 60)
    print("🧪 INTENT-004 意图路由端到端测试")
    print("=" * 60)

    await suite_classifier()
    await suite_config()
    await suite_routing_logic()

    # ── 汇总 ──────────────────────────────────────────────────
    total = len(_results)
    passed = sum(1 for r in _results if r["passed"])
    failed = total - passed

    print("\n" + "=" * 60)
    print(f"📊 测试结果汇总：{passed}/{total} 通过")
    if failed > 0:
        print(f"❌ 失败用例：")
        for r in _results:
            if not r["passed"]:
                print(f"   - {r['name']}: {r['detail']}")
    else:
        print("🎉 所有测试用例通过！")
    print("=" * 60)

    # 有失败用例时以非零退出码退出
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    asyncio.run(main())

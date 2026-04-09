#!/bin/bash
# start.sh - 一键启动 RAG 知识库系统

set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
UV="$HOME/.local/bin/uv"

echo "=================================================="
echo "  🤖 AI产品顾问 · PM知识库 RAG 系统"
echo "=================================================="

cd "$PROJECT_DIR"

# 检查 Ollama 是否运行
if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "⚠️  Ollama 未运行，正在启动..."
    ollama serve &
    sleep 3
    echo "✅ Ollama 已启动"
else
    echo "✅ Ollama 运行中"
fi

# 检查 qwen2.5:14b 是否已下载
if ! ollama list 2>/dev/null | grep -q "qwen2.5:14b"; then
    echo "⚠️  qwen2.5:14b 模型未找到，正在拉取..."
    ollama pull qwen2.5:14b
fi

# 检查索引是否已构建
if [ ! -d "$PROJECT_DIR/data/chroma" ]; then
    echo ""
    echo "📦 首次运行，开始构建知识库索引..."
    echo "   （BGE-M3 模型首次下载约 2.3GB，请耐心等待）"
    echo ""
    $UV run python build_index.py
fi

# 启动 Chainlit 应用
echo ""
echo "🚀 启动对话界面..."
echo "   浏览器访问：http://localhost:8000"
echo "   按 Ctrl+C 停止服务"
echo ""
$UV run chainlit run app.py --host 0.0.0.0 --port 8000

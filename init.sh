#!/usr/bin/env bash
# =============================================================================
# init.sh — 幂等性环境初始化 & 启动脚本
# 用途：长任务恢复现场，确保开发环境进入"待命状态"
# 幂等保证：执行 1 次和执行 100 次的结果完全一致
# 用法：./init.sh [--rebuild-index] [--no-start]
#   --rebuild-index  强制重建向量索引（即使已存在）
#   --no-start       只初始化环境，不启动 Chainlit 服务
# =============================================================================

set -euo pipefail

# ── 颜色输出 ──────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
info()    { echo -e "${BLUE}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

# ── 参数解析 ──────────────────────────────────────────────
REBUILD_INDEX=false
NO_START=false
for arg in "$@"; do
  case $arg in
    --rebuild-index) REBUILD_INDEX=true ;;
    --no-start)      NO_START=true ;;
    *) warn "未知参数：$arg，已忽略" ;;
  esac
done

# ── 项目根目录（脚本所在目录，绝对路径）──────────────────
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo ""
echo "============================================================"
echo "  🤖 my-rag · RAG 系统优化工程 · 环境初始化"
echo "  项目路径：$PROJECT_DIR"
echo "============================================================"
echo ""

# =============================================================================
# STEP 1: 依赖管理
# 检查 uv 是否安装，检查虚拟环境是否完整，安装缺失依赖
# 幂等：uv sync 会比对 uv.lock，已安装的包不会重复安装
# =============================================================================
info "STEP 1/5 · 检查依赖..."

# 检查 uv
UV_BIN=""
for candidate in "$HOME/.local/bin/uv" "$(which uv 2>/dev/null || true)"; do
  if [ -x "$candidate" ]; then
    UV_BIN="$candidate"
    break
  fi
done

if [ -z "$UV_BIN" ]; then
  warn "未找到 uv，正在安装..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  UV_BIN="$HOME/.local/bin/uv"
  success "uv 安装完成：$UV_BIN"
else
  success "uv 已就绪：$UV_BIN ($($UV_BIN --version))"
fi

# 同步依赖（幂等：已安装的包跳过）
info "同步 Python 依赖（基于 uv.lock）..."
$UV_BIN sync --quiet
success "依赖同步完成"

# =============================================================================
# STEP 2: 环境变量检查
# 检查 .env 是否存在，若不存在则从 .env.example 生成默认配置
# 幂等：.env 已存在时不覆盖，只检查必要字段
# =============================================================================
info "STEP 2/5 · 检查环境变量..."

ENV_FILE="$PROJECT_DIR/.env"
ENV_EXAMPLE="$PROJECT_DIR/.env.example"

if [ ! -f "$ENV_FILE" ]; then
  if [ -f "$ENV_EXAMPLE" ]; then
    warn ".env 不存在，从 .env.example 生成默认配置..."
    cp "$ENV_EXAMPLE" "$ENV_FILE"
    warn "⚠️  请编辑 .env 文件，填入真实的 API_KEY！"
    warn "   编辑命令：nano $ENV_FILE"
  else
    # .env.example 也不存在（项目初始状态），生成最小化默认配置
    warn ".env 和 .env.example 均不存在，生成最小化默认配置..."
    cat > "$ENV_FILE" << 'EOF'
# ── API 配置 ──────────────────────────────────────────────
# 内网 OpenAI 兼容 API（必填）
API_BASE_URL=https://newapi.waimai.st.sankuai.com/v1
API_KEY=your-api-key-here

# ── 模型配置 ──────────────────────────────────────────────
LLM_MODEL=deepseek-v3-friday
EMBED_MODEL=text-embedding-3-small

# ── 检索配置 ──────────────────────────────────────────────
TOP_K=6
SIMILARITY_CUTOFF=0.5
TOP_K_CANDIDATE_MULTIPLIER=3

# ── 路径配置 ──────────────────────────────────────────────
DOCS_DIR=./docs
CHROMA_DIR=./data/chroma
COLLECTION_NAME=pm_knowledge

# ── 功能开关 ──────────────────────────────────────────────
USE_HYDE=true
USE_RERANKER=true
USE_HYBRID_SEARCH=true
EOF
    warn "⚠️  请编辑 .env 文件，将 API_KEY 替换为真实值！"
  fi
else
  success ".env 文件已存在"
fi

# 检查必要字段（不暴露值，只检查是否设置）
MISSING_VARS=()
while IFS= read -r line; do
  # 跳过注释和空行
  [[ "$line" =~ ^#.*$ || -z "$line" ]] && continue
  key="${line%%=*}"
  value="${line#*=}"
  if [ -z "$value" ] || [ "$value" = "your-api-key-here" ]; then
    MISSING_VARS+=("$key")
  fi
done < <(grep -E "^API_KEY=" "$ENV_FILE" || true)

if [ ${#MISSING_VARS[@]} -gt 0 ]; then
  warn "以下配置项未填写：${MISSING_VARS[*]}"
  warn "系统将尝试启动，但 API 调用可能失败"
else
  success "环境变量检查通过"
fi

# =============================================================================
# STEP 3: 数据目录初始化
# 确保必要目录存在，检查向量索引状态
# 幂等：mkdir -p 对已存在目录无副作用
# =============================================================================
info "STEP 3/5 · 检查数据目录与索引..."

# 确保目录存在
mkdir -p "$PROJECT_DIR/data/chroma"
mkdir -p "$PROJECT_DIR/eval/reports"
mkdir -p "$PROJECT_DIR/src"
success "目录结构就绪"

# 检查向量索引
CHROMA_DB="$PROJECT_DIR/data/chroma/chroma.sqlite3"
if [ ! -f "$CHROMA_DB" ] || [ "$REBUILD_INDEX" = true ]; then
  if [ "$REBUILD_INDEX" = true ]; then
    info "强制重建索引（--rebuild-index 参数）..."
  else
    info "向量索引不存在，开始构建..."
  fi
  echo ""
  $UV_BIN run python build_index.py
  echo ""
  success "向量索引构建完成"
else
  # 检查索引文件大小（过小可能是空索引）
  DB_SIZE=$(du -k "$CHROMA_DB" | cut -f1)
  if [ "$DB_SIZE" -lt 10 ]; then
    warn "向量索引文件异常（大小 ${DB_SIZE}KB），建议重建：./init.sh --rebuild-index"
  else
    success "向量索引已存在（${DB_SIZE}KB），跳过构建"
  fi
fi

# =============================================================================
# STEP 4: 端口检查
# 检查 8000 端口是否被占用，处理冲突
# 幂等：每次都检查，不依赖上次状态
# =============================================================================
info "STEP 4/5 · 检查端口占用..."

APP_PORT=8000

check_port() {
  lsof -ti tcp:"$1" 2>/dev/null || true
}

PORT_PID=$(check_port $APP_PORT)
if [ -n "$PORT_PID" ]; then
  warn "端口 $APP_PORT 已被进程 $PORT_PID 占用"
  # 检查是否是 Chainlit 进程（幂等：如果已经是我们的服务，直接复用）
  PORT_CMD=$(ps -p "$PORT_PID" -o comm= 2>/dev/null || echo "unknown")
  if echo "$PORT_CMD" | grep -qi "python\|chainlit\|uvicorn"; then
    warn "检测到已有 Chainlit/Python 服务在运行（PID: $PORT_PID）"
    if [ "$NO_START" = false ]; then
      echo ""
      echo "  选项："
      echo "  [1] 终止旧进程并重新启动（推荐）"
      echo "  [2] 保留旧进程，退出本脚本"
      echo "  [3] 使用备用端口 8001"
      echo ""
      read -r -p "  请选择 [1/2/3]（默认 1，5秒后自动选择）: " -t 5 choice || choice="1"
      echo ""
      case "${choice:-1}" in
        1)
          kill "$PORT_PID" 2>/dev/null || true
          sleep 1
          success "旧进程已终止，继续启动..."
          ;;
        2)
          info "保留旧进程，脚本退出。访问：http://localhost:$APP_PORT"
          exit 0
          ;;
        3)
          APP_PORT=8001
          warn "切换到备用端口 $APP_PORT"
          ;;
      esac
    fi
  else
    error "端口 $APP_PORT 被非 Chainlit 进程占用（$PORT_CMD，PID: $PORT_PID）\n请手动释放端口后重试：kill $PORT_PID"
  fi
else
  success "端口 $APP_PORT 可用"
fi

# =============================================================================
# STEP 5: 启动服务
# 启动 Chainlit 对话界面
# =============================================================================
if [ "$NO_START" = true ]; then
  echo ""
  success "环境初始化完成（--no-start 模式，不启动服务）"
  echo ""
  echo "  手动启动命令："
  echo "  $UV_BIN run chainlit run app.py --host 0.0.0.0 --port $APP_PORT"
  echo ""
  exit 0
fi

info "STEP 5/5 · 启动 Chainlit 服务..."
echo ""
echo "============================================================"
echo "  🚀 服务启动中..."
echo "  浏览器访问：http://localhost:$APP_PORT"
echo "  按 Ctrl+C 停止服务"
echo "============================================================"
echo ""

exec $UV_BIN run chainlit run app.py --host 0.0.0.0 --port "$APP_PORT"

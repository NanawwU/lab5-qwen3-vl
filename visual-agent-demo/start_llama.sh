#!/bin/bash
# 启动 llama-server 加载 Qwen3-VL（macOS Metal 加速）
# 用法：./start_llama.sh [端口]
PORT="${1:-8080}"
MODEL_DIR="/Volumes/T7 1/llama-models/qwen3-vl-2b"
MODEL="$MODEL_DIR/Qwen3VL-2B-Instruct-Q4_K_M.gguf"
MMPROJ="$MODEL_DIR/mmproj-Qwen3VL-2B-Instruct-F16.gguf"

if [ ! -f "$MODEL" ] || [ ! -f "$MMPROJ" ]; then
  echo "模型文件缺失："
  echo "  语言模型 $MODEL"
  echo "  视觉投影 $MMPROJ"
  exit 1
fi

# 清理占用端口的旧进程
OLD_PID=$(lsof -nP -iTCP:"$PORT" -sTCP:LISTEN -t 2>/dev/null)
if [ -n "$OLD_PID" ]; then
  echo "端口 $PORT 被占用，先终止进程 $OLD_PID"
  kill "$OLD_PID" 2>/dev/null
  sleep 2
fi

echo "启动 llama-server @ 127.0.0.1:$PORT"
exec llama-server \
  -m "$MODEL" \
  --mmproj "$MMPROJ" \
  --host 127.0.0.1 \
  --port "$PORT" \
  -c 4096 \
  -ngl 99

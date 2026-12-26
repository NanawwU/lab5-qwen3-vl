#!/bin/bash
# 一键启动 Lab5：清理端口 → 启动 llama-server → 等待就绪 → 启动 Flask → 打开浏览器
set -u
cd "$(dirname "$0")"

LLAMA_PORT=8080
FLASK_PORT=5003
PY=/Users/fanke/miniconda3/envs/lab2-ext/bin/python

echo "=== 1. 清理旧进程 ==="
for P in $LLAMA_PORT $FLASK_PORT; do
  PID=$(lsof -nP -iTCP:"$P" -sTCP:LISTEN -t 2>/dev/null)
  if [ -n "$PID" ]; then
    echo "  端口 $P 被 PID $PID 占用，终止中"
    kill "$PID" 2>/dev/null
    sleep 2
  fi
done

echo "=== 2. 启动 llama-server（Metal 加速）==="
nohup ./start_llama.sh "$LLAMA_PORT" > llama_server.log 2>&1 &
echo "  日志：llama_server.log"

echo "=== 3. 等待模型加载 ==="
for i in $(seq 1 90); do
  if curl -s -m 2 "http://127.0.0.1:$LLAMA_PORT/health" | grep -q '"ok"'; then
    echo "  模型就绪（${i}次探测）"
    break
  fi
  sleep 2
  if [ "$i" = 90 ]; then
    echo "  等待超时，请查看 llama_server.log"
    exit 1
  fi
done

echo "=== 4. 启动 Flask ==="
nohup "$PY" app.py > flask.log 2>&1 &
sleep 3
curl -s "http://127.0.0.1:$FLASK_PORT/api/status" && echo

echo "=== 5. 打开浏览器 ==="
open "http://127.0.0.1:$FLASK_PORT"
echo "完成。停止服务：kill \$(lsof -nP -iTCP:$LLAMA_PORT -sTCP:LISTEN -t) \$(lsof -nP -iTCP:$FLASK_PORT -sTCP:LISTEN -t)"

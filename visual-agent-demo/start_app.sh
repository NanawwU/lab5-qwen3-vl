#!/bin/bash
# 一键启动视觉 Agent 版：复用 llama-server(8080)，只起自己的 Flask(5001)
set -u
cd "$(dirname "$0")"

LLAMA_PORT=8080
FLASK_PORT=5001
PY=/Users/fanke/miniconda3/envs/lab2-ext/bin/python

echo "=== 1. 清理本应用的 Flask 端口（不动 Lab5 的服务）==="
PID=$(lsof -nP -iTCP:"$FLASK_PORT" -sTCP:LISTEN -t 2>/dev/null)
if [ -n "$PID" ]; then
  echo "  端口 $FLASK_PORT 被 PID $PID 占用，终止中"
  kill "$PID" 2>/dev/null
  sleep 2
fi

echo "=== 2. 检查 llama-server ==="
if curl -s -m 3 "http://127.0.0.1:$LLAMA_PORT/health" | grep -q '"ok"'; then
  echo "  复用已在运行的 llama-server（模型只加载一份，两个应用共用）"
else
  echo "  启动 llama-server（Metal 加速）"
  nohup ./start_llama.sh "$LLAMA_PORT" > llama_server.log 2>&1 &
  for i in $(seq 1 90); do
    if curl -s -m 2 "http://127.0.0.1:$LLAMA_PORT/health" | grep -q '"ok"'; then
      echo "  模型就绪"
      break
    fi
    sleep 2
    if [ "$i" = 90 ]; then
      echo "  等待超时，请查看 llama_server.log"
      exit 1
    fi
  done
fi

echo "=== 3. 启动 Flask ==="
nohup "$PY" app.py > flask.log 2>&1 &
sleep 3
curl -s "http://127.0.0.1:$FLASK_PORT/api/status" && echo

echo "=== 4. 打开浏览器 ==="
open "http://127.0.0.1:$FLASK_PORT"
echo "完成。Lab5 仍在 http://127.0.0.1:5003"

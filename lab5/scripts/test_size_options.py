"""不同图片尺寸的性能测试

与 PDF 示例的关键区别：资源监控针对 llama-server 进程本身，而不是测试脚本进程。
CPU 使用率用「进程 CPU 时间增量 / 墙钟时间 / 核数」计算，比 cpu_percent 采样更准确。
"""

import csv
import os
import statistics
import sys
import time
from datetime import datetime

import psutil
import requests

BASE = os.getenv("FLASK_BASE", "http://127.0.0.1:5003")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE = os.path.join(ROOT, "samples", "test_shapes.jpg")
CSV_PATH = os.path.join(ROOT, "test_report.csv")
SIZES = ["tiny", "small", "medium", "large"]
# 每轮换一个提问，避免 llama-server 按前缀复用 KV 缓存导致耗时虚低
PROMPTS = [
    "请详细描述这张图片的内容",
    "这张图里主要有哪些物体",
    "用一句话概括图片画面",
    "图片的主色调是什么",
]
HEADER = ["测试时间", "测试功能", "图片尺寸", "推理模式", "响应时间(秒)", "语音识别准确率(%)",
          "内存占用(MB)", "CPU使用率(%)", "测试结果"]


def find_llama_process():
    """定位 llama-server 进程，用于监控真实推理资源占用

    先按进程名精确匹配，避免误匹配到命令行里含 llama-server 的 shell 包装进程。
    """
    fallback = None
    for proc in psutil.process_iter(["name", "cmdline"]):
        name = (proc.info["name"] or "").lower()
        cmdline = " ".join(proc.info["cmdline"] or []).lower()
        if name in ("llama-server", "llama-server.exe"):
            return proc
        if fallback is None and "llama-server" in cmdline and not name.startswith(("bash", "zsh", "sh")):
            fallback = proc
    return fallback


def measure(image_path, size, mode_label, prompt="请详细描述这张图片的内容"):
    proc = find_llama_process()
    cpu_before = sum(proc.cpu_times()[:2]) if proc else 0
    mem_before = proc.memory_info().rss / 1024 / 1024 if proc else 0

    wall_start = time.time()
    with open(image_path, "rb") as f:
        resp = requests.post(
            f"{BASE}/api/query",
            data={"prompt": prompt, "image_size": size},
            files={"image": f},
            timeout=600,
        )
    wall = time.time() - wall_start

    cpu_after = sum(proc.cpu_times()[:2]) if proc else 0
    mem_after = proc.memory_info().rss / 1024 / 1024 if proc else 0

    data = resp.json()
    cores = psutil.cpu_count() or 1
    return {
        "size": size,
        "client_time": round(wall, 2),
        "server_time": data.get("response_time", "/"),
        "mem_delta": round(mem_after - mem_before, 1),
        "mem_total": round(mem_after, 1),
        "cpu": round((cpu_after - cpu_before) / wall / cores * 100, 1) if wall > 0 else 0,
        "ok": "error" not in data,
        "answer": (data.get("response") or data.get("error") or "")[:60].replace("\n", " "),
    }


def main():
    proc = find_llama_process()
    if not proc:
        print("未检测到 llama-server 进程，请先运行 ./start_llama.sh")
        return
    print(f"监控进程: PID {proc.pid}")

    # llama-server 会复用相同前缀的 KV 缓存，重复同一张图会让耗时虚低，
    # 因此每轮换一张不同图片，保证测到的是冷启动推理耗时
    images = sorted(
        os.path.join(ROOT, "samples", f)
        for f in os.listdir(os.path.join(ROOT, "samples"))
        if f.startswith("test_") and f.lower().endswith(".jpg")
    )
    repeat = int(os.getenv("BENCH_REPEAT", "3"))
    mode = "CPU(-ngl 0)" if "--cpu" in sys.argv else "GPU(Metal, -ngl 99)"
    print(f"每组重复 {repeat} 次，共 {len(images)} 张图片轮换\n")

    results = []
    print(f"{'尺寸':<8}{'耗时列表':<28}{'中位数(s)':>10}{'内存变化MB':>12}{'CPU%':>8}")
    for size in SIZES:
        runs = []
        for i in range(repeat):
            r = measure(images[i % len(images)], size, mode, PROMPTS[i % len(PROMPTS)])
            runs.append(r)
        times = [r["server_time"] for r in runs if isinstance(r["server_time"], (int, float))]
        avg = round(statistics.median(times), 2) if times else 0
        print(f"{size:<8}{str(times):<28}{avg:>10}"
              f"{statistics.mean([r['mem_delta'] for r in runs]):>12.1f}"
              f"{statistics.mean([r['cpu'] for r in runs]):>8.1f}")
        results.append({
            "size": size,
            "times": times,
            "avg": avg,
            "mem": statistics.mean([r["mem_delta"] for r in runs]),
            "cpu": statistics.mean([r["cpu"] for r in runs]),
            "ok": all(r["ok"] for r in runs),
        })

    new_file = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(HEADER)
        for r in results:
            writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), f"图片单模态(中位数r{repeat})",
                             r["size"], mode, r["avg"], "/", round(r["mem"], 1), round(r["cpu"], 1),
                             "通过" if r["ok"] else "失败"])
    print(f"\n已写入 {CSV_PATH}")


if __name__ == "__main__":
    main()

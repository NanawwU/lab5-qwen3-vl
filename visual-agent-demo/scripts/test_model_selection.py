"""推理模式对比：GPU 加速（-ngl 99）与纯 CPU（-ngl 0）

llama-server 的层卸载参数只能在启动时指定，因此脚本会在两种模式各测一次，
中间提示你重启服务。macOS 上 GPU 指 Metal，Windows/Linux 指 CUDA，参数相同。
"""

import os
import time

import requests

BASE = os.getenv("FLASK_BASE", "http://127.0.0.1:5003")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE = os.path.join(ROOT, "samples", "test_shapes.jpg")
PROMPT = "详细描述图片内容，包括物体、颜色、场景"


def test_mode(mode, image_path, size="medium"):
    print(f"\n>>> 测试推理模式：{mode}")
    start = time.time()
    with open(image_path, "rb") as f:
        resp = requests.post(f"{BASE}/api/query",
                             data={"prompt": PROMPT, "image_size": size},
                             files={"image": f}, timeout=900)
    wall = time.time() - start
    data = resp.json()
    if "error" in data:
        print("错误：", data["error"])
        return None
    print("响应内容：", data["response"][:80].replace("\n", " "), "…")
    print(f"服务端推理：{data['response_time']}s / 客户端总耗时：{wall:.2f}s")
    return data["response_time"]


def main():
    times = {}
    for mode, hint in [("GPU 加速（-ngl 99）", "./start_llama.sh"),
                       ("纯 CPU（-ngl 0）", "llama-server -m <模型> --mmproj <投影> -ngl 0 -c 4096")]:
        input(f"\n请把 llama-server 切换为「{mode}」并重启（{hint}），完成后按回车继续…")
        times[mode] = test_mode(mode, IMAGE)

    gpu, cpu = times.get("GPU 加速（-ngl 99）"), times.get("纯 CPU（-ngl 0）")
    if gpu and cpu:
        print(f"\n加速比：{cpu / gpu:.1f} 倍（CPU 耗时 / GPU 耗时）")
    else:
        print("\n有测试失败，无法计算加速比")


if __name__ == "__main__":
    main()

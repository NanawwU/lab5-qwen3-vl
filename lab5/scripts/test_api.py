"""接口测试：图片问答 + 纯文本问答，并把结果写入 test_report.csv"""

import csv
import os
import time
from datetime import datetime

import requests

BASE = os.getenv("FLASK_BASE", "http://127.0.0.1:5003")
CSV_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "test_report.csv")
HEADER = ["测试时间", "测试功能", "图片尺寸", "推理模式", "响应时间(秒)", "语音识别准确率(%)",
          "内存占用(MB)", "CPU使用率(%)", "测试结果"]


def append_report(row):
    """追加一行测试记录，文件不存在时先写表头"""
    new_file = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(HEADER)
        writer.writerow(row)


def query(prompt, image_path=None, size="small"):
    data = {"prompt": prompt, "image_size": size}
    files = None
    if image_path:
        files = {"image": open(image_path, "rb")}
    try:
        resp = requests.post(f"{BASE}/api/query", data=data, files=files, timeout=300)
        return resp.status_code, resp.json()
    finally:
        if files:
            files["image"].close()


def main():
    image = os.path.join(os.path.dirname(os.path.dirname(__file__)), "samples", "test_shapes.jpg")

    print("=== 1. 图片问答 ===")
    status, data = query("这张图里有哪些几何形状？分别是什么颜色？", image, "small")
    print("状态码:", status)
    print("回答:", data.get("response") or data.get("error"))
    print("服务端推理耗时:", data.get("response_time"), "秒")
    append_report([datetime.now().strftime("%Y-%m-%d %H:%M"), "图片+文本", "small", "GPU(Metal)",
                   data.get("response_time", "/"), "/", "/", "/",
                   "通过" if "error" not in data else "失败"])

    print("\n=== 2. 纯文本问答 ===")
    status, data = query("用一句话说明什么是多模态模型。")
    print("状态码:", status)
    print("回答:", data.get("response") or data.get("error"))
    time.sleep(1)

    print("\n=== 3. 客户端总耗时（含图片上传与预处理）===")
    t0 = time.time()
    query("描述图片内容", image, "medium")
    print(f"客户端总耗时: {time.time() - t0:.2f} 秒")


if __name__ == "__main__":
    main()

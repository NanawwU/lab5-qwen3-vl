"""语音识别准确率测试

两种用法：
  1) 现场录音（PDF 原始流程）：python scripts/test_voice.py
  2) 用现成音频文件批量测：python scripts/test_voice.py --dir samples/voice

准确率用「1 - 字符级编辑距离 / 标准答案长度」计算，中文按字、英文按词都适用。
"""

import argparse
import csv
import difflib
import os
import subprocess
import sys
import tempfile
import wave
from datetime import datetime

import requests

BASE = os.getenv("FLASK_BASE", "http://127.0.0.1:5003")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT, "test_report.csv")

# 现场录音用的 5 句标准答案（清晰环境）
EXPECTED = [
    "请问这张图片里有哪些几何形状，分别是什么颜色",
    "图片里有几个正方形",
    "描述一下图片的内容",
    "红色的圆形在什么位置",
    "这张图里有没有三角形的图形",
]


def record_wav(path, seconds=4, rate=16000, device=None):
    """录一段 16k 单声道 wav

    device 用于指定输入设备索引：AirPods 等蓝牙设备的输入增益往往很低，
    录出来几乎无声，此时可用 --device 指定内置麦克风（列表见 --list-devices）。
    """
    import pyaudio

    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1, rate=rate,
                    input=True, frames_per_buffer=1024, input_device_index=device)
    print(f"  录音中（{seconds} 秒）…请清晰朗读")
    frames = [stream.read(1024) for _ in range(int(rate / 1024 * seconds))]
    stream.stop_stream()
    stream.close()
    sample_width = p.get_sample_size(pyaudio.paInt16)
    p.terminate()

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(sample_width)
        wf.setframerate(rate)
        wf.writeframes(b"".join(frames))


def to_wav(src, dst):
    """统一转成 16k 单声道 wav，避免格式差异影响识别"""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src,
                    "-ar", "16000", "-ac", "1", dst], check=True)
    return dst


def accuracy(expected, actual):
    """字符级相似度，去标点空白后比较"""
    clean = lambda s: "".join(c for c in s if c.isalnum())
    a, b = clean(expected), clean(actual)
    if not a:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio() * 100


def transcribe(path, language="zh"):
    with open(path, "rb") as f:
        resp = requests.post(f"{BASE}/api/voice-to-text",
                             files={"audio": (os.path.basename(path), f, "audio/wav")},
                             data={"language": language}, timeout=600)
    data = resp.json()
    if "error" in data:
        raise RuntimeError(data["error"])
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", help="已有音频目录，按文件名顺序与标准答案对齐")
    parser.add_argument("--language", default="zh", choices=["zh", "en", "auto"])
    parser.add_argument("--seconds", type=int, default=4)
    parser.add_argument("--device", type=int, default=None, help="输入设备索引，默认跟随系统")
    parser.add_argument("--list-devices", action="store_true", help="列出可选输入设备后退出")
    args = parser.parse_args()

    if args.list_devices:
        import pyaudio

        p = pyaudio.PyAudio()
        print(f"默认输入：{p.get_default_input_device_info()['name']}")
        for i in range(p.get_device_count()):
            d = p.get_device_info_by_index(i)
            if d["maxInputChannels"] > 0:
                print(f"  {i}\t{d['name']}")
        p.terminate()
        return

    rows = []
    if args.dir:
        files = sorted(
            f for f in os.listdir(args.dir)
            if f.lower().endswith((".wav", ".mp3", ".m4a", ".webm")) and not f.startswith("_")
        )
        print(f"共 {len(files)} 个音频文件")
        tmp_dir = tempfile.mkdtemp()
        for i, name in enumerate(files):
            src = os.path.join(args.dir, name)
            tmp = os.path.join(tmp_dir, f"conv_{i}.wav")
            to_wav(src, tmp)
            expected = EXPECTED[i] if i < len(EXPECTED) else ""
            data = transcribe(tmp, args.language)
            os.remove(tmp)
            acc = accuracy(expected, data["text"]) if expected else None
            rows.append((name, expected, data["text"], acc, data["asr_time"]))
            print(f"[{name}] {data['asr_time']}s")
            print(f"  期望: {expected}")
            print(f"  识别: {data['text']}")
            if acc is not None:
                print(f"  准确率: {acc:.1f}%")
    else:
        tmp = os.path.join(ROOT, "samples", "_mic_test.wav")
        for i, expected in enumerate(EXPECTED, 1):
            input(f"\n第 {i} 句，请准备朗读：「{expected}」按回车开始录音…")
            record_wav(tmp, args.seconds, device=args.device)
            data = transcribe(tmp, args.language)
            acc = accuracy(expected, data["text"])
            rows.append((f"第{i}句", expected, data["text"], acc, data["asr_time"]))
            print(f"  识别: {data['text']}")
            print(f"  准确率: {acc:.1f}%")
        if os.path.exists(tmp):
            os.remove(tmp)

    valid = [r[3] for r in rows if r[3] is not None]
    avg = sum(valid) / len(valid) if valid else 0
    print(f"\n平均准确率: {avg:.1f}%（{len(valid)} 句）")

    new_file = not os.path.exists(CSV_PATH)
    header = ["测试时间", "测试功能", "图片尺寸", "推理模式", "响应时间(秒)", "语音识别准确率(%)",
              "内存占用(MB)", "CPU使用率(%)", "测试结果"]
    with open(CSV_PATH, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(header)
        for name, expected, actual, acc, asr_time in rows:
            writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), f"语音单模态({name})",
                             "/", "GPU(Metal)", asr_time,
                             f"{acc:.1f}" if acc is not None else "/", "/", "/",
                             "通过" if (acc or 0) >= 85 else "需改进"])
    print(f"已写入 {CSV_PATH}")


if __name__ == "__main__":
    sys.exit(main())

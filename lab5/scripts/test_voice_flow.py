"""多模态联合流程测试：语音 → 文字 → 图片联合问答

完整记录三段耗时：语音识别、模型推理、端到端总耗时。
支持 --audio 指定现成音频，便于无麦克风环境复测。
"""

import argparse
import os
import subprocess
import sys
import time
import wave

import requests

BASE = os.getenv("FLASK_BASE", "http://127.0.0.1:5003")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE = os.path.join(ROOT, "samples", "test_shapes.jpg")


def record_wav(path, seconds=4, rate=16000):
    import pyaudio

    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1, rate=rate,
                    input=True, frames_per_buffer=1024)
    print(f"录制语音（{seconds} 秒，请说出关于图片的问题）…")
    frames = [stream.read(1024) for _ in range(int(rate / 1024 * seconds))]
    stream.stop_stream()
    stream.close()
    width = p.get_sample_size(pyaudio.paInt16)
    p.terminate()
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(width)
        wf.setframerate(rate)
        wf.writeframes(b"".join(frames))


def to_wav(src, dst):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src,
                    "-ar", "16000", "-ac", "1", dst], check=True)
    return dst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", help="已有音频文件路径")
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--size", default="small")
    parser.add_argument("--seconds", type=int, default=4)
    parser.add_argument("--language", default="auto")
    args = parser.parse_args()

    audio_path = args.audio
    temp_created = False
    if not audio_path:
        audio_path = os.path.join(ROOT, "samples", "_flow_voice.wav")
        record_wav(audio_path, args.seconds)
        temp_created = True
    elif not audio_path.lower().endswith(".wav"):
        converted = os.path.join(ROOT, "samples", "_flow_voice.wav")
        audio_path = to_wav(audio_path, converted)
        temp_created = True

    total_start = time.time()

    # 第一步：语音转文字
    with open(audio_path, "rb") as f:
        asr = requests.post(f"{BASE}/api/voice-to-text",
                            files={"audio": (os.path.basename(audio_path), f, "audio/wav")},
                            data={"language": args.language}, timeout=600).json()
    if "error" in asr:
        print("语音识别失败:", asr["error"])
        return 1
    print(f"\n[1] 语音转文字：{asr['text']}（{asr['asr_time']}s，语言 {asr['language']}）")

    # 第二步：把识别文本与图片一起送入模型
    with open(args.image, "rb") as f:
        result = requests.post(f"{BASE}/api/query",
                               data={"prompt": asr["text"], "image_size": args.size},
                               files={"image": f}, timeout=600).json()
    if "error" in result:
        print("多模态请求失败:", result["error"])
        return 1

    total = time.time() - total_start
    print(f"[2] 多模态联合响应（推理 {result['response_time']}s）：\n{result['response']}")
    print(f"\n[3] 端到端总耗时：{total:.2f}s（语音 {asr['asr_time']}s + 推理 {result['response_time']}s）")

    if temp_created and os.path.exists(audio_path):
        os.remove(audio_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

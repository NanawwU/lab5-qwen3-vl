"""Qwen3-VL 多模态交互系统后端

链路：浏览器 → Flask（本文件）→ llama-server（Qwen3-VL 多模态推理）
语音路径：音频 → Whisper 转文字 → 文本与图片一起送入模型
"""

import base64
import io
import os
import tempfile
import time
import uuid
from threading import Thread

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from PIL import Image

load_dotenv()

app = Flask(__name__)

# llama-server 的 OpenAI 兼容接口地址（启动方式见 start_llama.sh）
LLAMA_API = os.getenv("LLAMA_API_BASE", "http://127.0.0.1:8080/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "qwen3-vl-2b")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
DEFAULT_ASR_LANGUAGE = os.getenv("ASR_LANGUAGE", "auto")

MAX_IMAGE_BYTES = 10 * 1024 * 1024
ALLOWED_FORMATS = {"JPEG", "PNG"}
SIZE_MAP = {
    "tiny": (250, 250),
    "small": (512, 512),
    "medium": (768, 768),
    "large": (1024, 1024),
}

# 本机请求必须绕开系统 HTTP 代理：否则 127.0.0.1 上的 llama-server 会被转给代理而失败，
# 表现为页面顶部状态显示「服务异常」，但命令行 curl 又能通
_session = requests.Session()
_session.trust_env = False

# Whisper 首次使用时才加载，避免拖慢启动
_voice_model = None
# 异步任务表：task_id -> {"status": ..., "result"/"error": ...}
_async_tasks = {}


def transcribe_audio(model, path, language):
    """按指定语言或自动检测语言做识别

    自动模式下先用模型自身的语种检测（只需一次编码），再按检出的语种转写。
    中文输出可能是繁体，统一转简体保证可读性；不使用简体提示词，
    因为实测提示词会干扰短句识别（见实验报告的问题分析）。
    """
    detected = language
    if not detected:
        import whisper

        audio = whisper.load_audio(path)
        mel = whisper.log_mel_spectrogram(
            whisper.pad_or_trim(audio), n_mels=model.dims.n_mels
        ).to(model.device)
        _, probs = model.detect_language(mel)
        detected = max(probs, key=probs.get)

    result = model.transcribe(path, language=detected)
    text = result["text"].strip()

    if detected == "zh":
        try:
            from zhconv import convert

            text = convert(text, "zh-cn")
        except ImportError:
            pass
    return text, detected


def get_voice_model():
    global _voice_model
    if _voice_model is None:
        import whisper

        _voice_model = whisper.load_model(WHISPER_MODEL)
    return _voice_model


def prepare_image(file_storage, size_key):
    """校验并把图片统一处理为可送入模型的 JPEG Base64

    校验顺序：文件大小 → 真实格式（用 PIL 打开而不是看扩展名）→ 缩放 → RGB → JPEG
    """
    file_storage.seek(0, os.SEEK_END)
    if file_storage.tell() > MAX_IMAGE_BYTES:
        raise ValueError("图片大小限制 10MB")
    file_storage.seek(0)

    try:
        img = Image.open(file_storage)
        img.load()
    except Exception:
        raise ValueError("仅支持 JPG/PNG 格式图片")

    if img.format not in ALLOWED_FORMATS:
        raise ValueError("仅支持 JPG/PNG 格式图片")

    target = SIZE_MAP[size_key]
    img = img.convert("RGB").resize(target, Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def call_qwen_vl(prompt, image_base64=None, max_tokens=512):
    """调用 llama-server 的 OpenAI 兼容多模态接口

    content 是分段数组：文本段给指令，图片段给视觉输入，两者由模型联合理解
    """
    content = [{"type": "text", "text": prompt}]
    if image_base64:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
            }
        )

    resp = _session.post(
        f"{LLAMA_API}/chat/completions",
        json={
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def status():
    """供前端判断 AI 服务是否就绪，避免用户点击后才发现模型没启动"""
    try:
        r = _session.get(f"{LLAMA_API.replace('/v1', '')}/health", timeout=3)
        llama_ok = r.status_code == 200
    except requests.exceptions.RequestException:
        llama_ok = False
    return jsonify(
        {
            "llama_server": llama_ok,
            "whisper_loaded": _voice_model is not None,
            "whisper_model": WHISPER_MODEL,
            "model": MODEL_NAME,
        }
    )


@app.route("/api/query", methods=["POST"])
def query_ai():
    """图片 + 文本（或纯文本）联合请求"""
    try:
        prompt = request.form.get("prompt", "").strip()
        image_size = request.form.get("image_size", "small")
        image_file = request.files.get("image")

        if not prompt and not image_file:
            return jsonify({"error": "请输入文本或上传图片"}), 400
        if image_size not in SIZE_MAP:
            return jsonify({"error": f"不支持的图片尺寸：{image_size}"}), 400

        image_base64 = None
        if image_file and image_file.filename:
            try:
                image_base64 = prepare_image(image_file, image_size)
            except ValueError as e:
                return jsonify({"error": str(e)}), 400

        start = time.time()
        answer = call_qwen_vl(prompt or "请描述这张图片的内容", image_base64)
        return jsonify(
            {
                "response": answer,
                "response_time": round(time.time() - start, 2),
                "image_size": image_size if image_base64 else None,
            }
        )

    except requests.exceptions.ConnectionError:
        return jsonify({"error": "AI 服务未启动，请先运行 start_llama.sh"}), 500
    except requests.exceptions.Timeout:
        return jsonify({"error": "模型推理超时，请重试或换更小的图片尺寸"}), 504
    except requests.exceptions.HTTPError as e:
        return jsonify({"error": f"模型服务返回异常：{e}"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/voice-to-text", methods=["POST"])
def voice_to_text():
    """语音转文字：只做识别，不接触图片"""
    if "audio" not in request.files:
        return jsonify({"error": "未收到音频数据"}), 400

    language = request.form.get("language", DEFAULT_ASR_LANGUAGE)
    language = None if language in ("auto", "", None) else language

    suffix = os.path.splitext(request.files["audio"].filename or "")[1] or ".webm"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            request.files["audio"].save(tmp)
            temp_path = tmp.name

        start = time.time()
        model = get_voice_model()
        text, detected = transcribe_audio(model, temp_path, language)
        return jsonify(
            {
                "text": text,
                "language": detected,
                "asr_time": round(time.time() - start, 2),
            }
        )
    except Exception as e:
        return jsonify({"error": f"语音识别失败：{e}"}), 500
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def _run_async(task_id, prompt, image_base64):
    try:
        answer = call_qwen_vl(prompt, image_base64)
        _async_tasks[task_id] = {"status": "completed", "result": answer}
    except Exception as e:
        _async_tasks[task_id] = {"status": "failed", "error": str(e)}


@app.route("/generate_async", methods=["POST"])
def generate_async():
    """异步提交：先登记任务再起线程，避免线程过快完成导致状态被覆盖回 processing"""
    task_id = str(uuid.uuid4())
    prompt = request.form.get("prompt", "").strip()
    image_file = request.files.get("image")

    image_base64 = None
    if image_file and image_file.filename:
        try:
            image_base64 = prepare_image(image_file, request.form.get("image_size", "small"))
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

    if not prompt and not image_base64:
        return jsonify({"error": "请输入文本或上传图片"}), 400

    _async_tasks[task_id] = {"status": "processing"}
    Thread(target=_run_async, args=(task_id, prompt, image_base64), daemon=True).start()
    return jsonify({"task_id": task_id, "status": "processing"})


@app.route("/get_async_result/<task_id>", methods=["GET"])
def get_async_result(task_id):
    task = _async_tasks.get(task_id)
    if not task:
        return jsonify({"error": "任务不存在"}), 404
    return jsonify(task)


if __name__ == "__main__":
    port = int(os.getenv("FLASK_PORT", "5003"))
    app.run(host="127.0.0.1", port=port, debug=False)

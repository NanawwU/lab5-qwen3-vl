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


# ============ 延伸实验：视觉工具调用（Visual Agent）============
import json
import re

from tools import TOOLS

AGENT_SYSTEM_PROMPT = (
    "你是一个视觉 Agent，通过多轮观察图片来回答用户问题。每轮只做一件事：调用一个工具，或给出最终答案。\n"
    "可用工具：\n"
    "1. crop_zoom：裁剪并放大指定区域，参数 bbox=[x1,y1,x2,y2]，为 0~1000 归一化整数坐标，"
    "(0,0) 是左上角，(1000,1000) 是右下角。用于看清小物体和小字。\n"
    "2. grid_overlay：在图片上叠加坐标网格以辅助定位，无参数。\n"
    "3. enhance：锐化并增强对比度，用于文字模糊，无参数。\n"
    "规则：\n"
    "- 若当前图片已能清楚回答问题，直接给出最终答案，不要调用工具。\n"
    "- 只有目标太小或文字看不清时才用 crop_zoom，bbox 要覆盖目标并留少量边距。\n"
    "- 需要全局视野的问题（数数量、从左数第几个、位置关系、比较多个物体）不要用 crop_zoom，"
    "裁剪会丢掉其他物体，应直接根据完整图片回答。\n"
    "- 只有上面三个工具可用，没有 count、ocr 等其他工具；数数量时直接输出 final 答案。\n"
    "- 不确定目标位置时先用 grid_overlay 定位。\n"
    "- 不要对同一区域重复调用同一个工具。\n"
    "- 回灌给你的图片已经是放大后的局部，请直接读图回答，不要再次裁剪同一位置。\n"
    "坐标示例：目标在正中央时 bbox 约 [400,400,600,600]；在右下角时约 [700,700,950,950]。\n"
    "只输出一行 JSON，不要输出任何其他文字，不要使用代码块：\n"
    '{"action": "crop_zoom", "bbox": [x1, y1, x2, y2], "reason": "原因"}\n'
    '或 {"action": "grid_overlay"} 或 {"action": "enhance"}\n'
    '最终答案：{"action": "final", "answer": "答案内容"}'
)

MAX_STEPS = 3
AGENT_DEBUG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent_runs")


def to_base64(img):
    """PIL 图像 -> JPEG base64，与 /api/query 的 data URI 约定一致"""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def parse_action(text):
    """从模型输出提取 JSON 动作，容忍代码块包裹、前后解释文字与尾随内容

    用 raw_decode 而不是贪婪正则：模型若连着输出两个 JSON，贪婪匹配会把它们
    拼成一个无法解析的串，raw_decode 只取第一个完整对象。
    """
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start == -1:
        return {"action": "final", "answer": text.strip()}
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
        if isinstance(obj, dict):
            if "action" not in obj and "answer" in obj:
                obj["action"] = "final"
            return obj
    except json.JSONDecodeError:
        pass
    return {"action": "final", "answer": text.strip()}


def _agent_step(question, image_base64):
    """单轮决策：低温采样提高 JSON 输出的稳定性"""
    content = [
        {"type": "text", "text": AGENT_SYSTEM_PROMPT},
        {"type": "text", "text": f"用户问题：{question}\n请输出下一步 JSON 动作。"},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}},
    ]
    resp = _session.post(
        f"{LLAMA_API}/chat/completions",
        json={
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 400,
            "temperature": 0.1,
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def run_visual_agent(question, image_base64, max_steps=MAX_STEPS, run_dir=None):
    """ReAct 循环：模型决策 -> 执行工具 -> 图像回灌 -> 继续决策

    达到步数上限时退回一次直接回答；工具异常立即终止，不把错误图像回灌给模型。
    """
    trace = []
    current = image_base64
    for step in range(1, max_steps + 1):
        t0 = time.time()
        raw = _agent_step(question, current)
        action = parse_action(raw)
        trace.append({
            "step": step,
            "action": action.get("action"),
            "bbox": action.get("bbox"),
            "reason": action.get("reason"),
            "raw": raw[:300],
            "elapsed": round(time.time() - t0, 2),
        })

        if action.get("action") == "final":
            return {"answer": action.get("answer", ""), "trace": trace, "stop_reason": "final"}

        # 模型容易对同一区域反复发同一个动作，继续循环只会空耗轮次，直接兜底回答
        signature = (action.get("action"), json.dumps(action.get("bbox"), sort_keys=True))
        if len(trace) >= 2:
            prev = trace[-2]
            if signature == (prev["action"], json.dumps(prev["bbox"], sort_keys=True)):
                answer = call_qwen_vl(question, current)
                return {"answer": answer, "trace": trace, "stop_reason": "repeat_action",
                        "note": "检测到与上一轮完全相同的动作，提前回退为直接回答"}

        tool = TOOLS.get(action.get("action"))
        if tool is None:
            return {"answer": f"未知工具：{action.get('action')}", "trace": trace,
                    "stop_reason": "unknown_tool"}

        # 模型在拿不准时爱输出 [0,0,1000,1000] 这种「裁全图」的无效动作，
        # 执行它只会得到一张放大版的原图并烧掉一轮，直接兜底回答
        if action["action"] == "crop_zoom":
            bbox = action.get("bbox") or []
            if len(bbox) == 4:
                try:
                    area = (float(bbox[2]) - float(bbox[0])) * (float(bbox[3]) - float(bbox[1])) / 1e6
                except (TypeError, ValueError):
                    area = 0
                if area > 0.8:
                    answer = call_qwen_vl(question, current)
                    return {"answer": answer, "trace": trace, "stop_reason": "noop_crop",
                            "note": "裁剪范围接近全图，判定为无效动作，直接根据当前图像回答"}
        try:
            img = Image.open(io.BytesIO(base64.b64decode(current)))
            if action["action"] == "crop_zoom":
                img = tool(img, action.get("bbox"))
            elif action["action"] == "grid_overlay":
                img = tool(img, action.get("step", 100))
            else:
                img = tool(img)
            current = to_base64(img)
            if run_dir:
                img.save(os.path.join(run_dir, f"step{step}_{action['action']}.jpg"), quality=92)
        except Exception as e:
            return {"answer": f"工具执行失败：{e}", "trace": trace, "stop_reason": "tool_error"}

    answer = call_qwen_vl(question, current)
    return {"answer": answer, "trace": trace, "stop_reason": "max_steps",
            "note": "达到最大步数，已回退为直接回答"}


@app.route("/api/agent_query", methods=["POST"])
def agent_query():
    """视觉 Agent 入口：使用原图，不做 image_size 缩放，否则裁剪放大只会得到模糊图"""
    try:
        prompt = request.form.get("prompt", "").strip()
        image_file = request.files.get("image")
        if not prompt or not image_file:
            return jsonify({"error": "视觉 Agent 模式需要同时提供图片和问题"}), 400

        image_file.seek(0, os.SEEK_END)
        if image_file.tell() > MAX_IMAGE_BYTES:
            return jsonify({"error": "图片大小限制 10MB"}), 400
        image_file.seek(0)
        try:
            img = Image.open(image_file)
            img.load()
        except Exception:
            return jsonify({"error": "仅支持 JPG/PNG 格式图片"}), 400
        if img.format not in ALLOWED_FORMATS:
            return jsonify({"error": "仅支持 JPG/PNG 格式图片"}), 400

        run_dir = os.path.join(AGENT_DEBUG_DIR, time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6])
        os.makedirs(run_dir, exist_ok=True)
        img.convert("RGB").save(os.path.join(run_dir, "step0_original.jpg"), quality=92)

        start = time.time()
        result = run_visual_agent(prompt, to_base64(img), run_dir=run_dir)
        result["response_time"] = round(time.time() - start, 2)
        result["run_dir"] = os.path.relpath(run_dir, os.path.dirname(os.path.abspath(__file__)))
        return jsonify(result)
    except requests.exceptions.ConnectionError:
        return jsonify({"error": "AI 服务未启动，请先运行 start_llama.sh"}), 500
    except requests.exceptions.Timeout:
        return jsonify({"error": "Agent 推理超时，请减少问题复杂度后重试"}), 504
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.getenv("FLASK_PORT", "5003"))
    app.run(host="127.0.0.1", port=port, debug=False)

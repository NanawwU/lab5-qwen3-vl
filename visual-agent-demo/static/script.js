// Qwen3-VL 多模态交互前端
// 语音走 MediaRecorder + 后端 Whisper，只用一个麦克风采集通道

const els = {
    statusChip: document.getElementById('service-status'),
    statusText: document.getElementById('status-text'),
    imageUpload: document.getElementById('image-upload'),
    imageSize: document.getElementById('image-size'),
    preview: document.getElementById('preview'),
    startRecord: document.getElementById('start-record'),
    stopRecord: document.getElementById('stop-record'),
    asrLanguage: document.getElementById('asr-language'),
    recordHint: document.getElementById('record-hint'),
    voiceText: document.getElementById('voice-text'),
    userPrompt: document.getElementById('user-prompt'),
    sendBtn: document.getElementById('send-btn'),
    waitLine: document.getElementById('wait-line'),
    waitText: document.getElementById('wait-text'),
    elapsed: document.getElementById('elapsed'),
    response: document.getElementById('ai-response'),
    meta: document.getElementById('meta-line'),
    agentMode: document.getElementById('agent-mode'),
    agentTrace: document.getElementById('agent-trace'),
};

let mediaRecorder = null;
let audioChunks = [];
let mediaStream = null;
let waitTimer = null;

// ---------- 服务状态 ----------
async function checkStatus() {
    try {
        const res = await fetch('/api/status');
        const data = await res.json();
        if (data.llama_server) {
            els.statusChip.dataset.state = 'ok';
            els.statusText.textContent = `AI 服务就绪 · ${data.model}`;
        } else {
            els.statusChip.dataset.state = 'down';
            els.statusText.textContent = 'AI 服务未启动（请运行 start_llama.sh）';
        }
    } catch {
        els.statusChip.dataset.state = 'down';
        els.statusText.textContent = '无法连接后端服务';
    }
}

// ---------- 图片预览 ----------
els.imageUpload.addEventListener('change', () => {
    const file = els.imageUpload.files[0];
    if (!file) {
        els.preview.hidden = true;
        return;
    }
    els.preview.src = URL.createObjectURL(file);
    els.preview.hidden = false;
});

// ---------- 等待状态 ----------
function startWaiting(text) {
    els.waitLine.hidden = false;
    els.waitText.textContent = text;
    const t0 = performance.now();
    els.elapsed.textContent = '0.0s';
    clearInterval(waitTimer);
    waitTimer = setInterval(() => {
        els.elapsed.textContent = ((performance.now() - t0) / 1000).toFixed(1) + 's';
    }, 100);
}

function stopWaiting() {
    clearInterval(waitTimer);
    waitTimer = null;
    els.waitLine.hidden = true;
}

function showResponse(text, isError = false) {
    els.response.textContent = text;
    els.response.classList.toggle('error', isError);
}

// ---------- 录音 ----------
els.startRecord.addEventListener('click', async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
        showResponse('当前浏览器不支持录音，请使用 Chrome / Edge', true);
        return;
    }
    try {
        mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
        showResponse('麦克风权限被拒绝，请在浏览器设置中允许访问', true);
        return;
    }

    audioChunks = [];
    mediaRecorder = new MediaRecorder(mediaStream);
    mediaRecorder.addEventListener('dataavailable', (e) => {
        if (e.data.size > 0) audioChunks.push(e.data);
    });
    // 关键：在 onstop 回调里读取音频并上传，stop() 是异步的
    mediaRecorder.addEventListener('stop', () => {
        const blob = new Blob(audioChunks, { type: mediaRecorder.mimeType });
        mediaStream.getTracks().forEach((t) => t.stop());
        uploadAudio(blob);
    });

    mediaRecorder.start();
    els.startRecord.disabled = true;
    els.stopRecord.disabled = false;
    els.recordHint.textContent = '录音中…';
    els.recordHint.classList.add('recording');
});

els.stopRecord.addEventListener('click', () => {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
    }
    els.startRecord.disabled = false;
    els.stopRecord.disabled = true;
    els.recordHint.textContent = '';
    els.recordHint.classList.remove('recording');
});

async function uploadAudio(blob) {
    const form = new FormData();
    form.append('audio', blob, 'record.webm');
    form.append('language', els.asrLanguage.value);

    startWaiting('正在识别语音');
    try {
        const res = await fetch('/api/voice-to-text', { method: 'POST', body: form });
        const data = await res.json();
        if (data.error) {
            showResponse(data.error, true);
            return;
        }
        els.voiceText.textContent = data.text || '（没有识别到内容）';
        if (data.text) {
            // 识别结果回填到输入框，用户可修改后发送
            els.userPrompt.value = data.text;
        }
        els.meta.textContent = `语音识别耗时 ${data.asr_time}s · 语言 ${data.language || '自动'}`;
    } catch {
        showResponse('网络异常，请检查后端服务是否运行', true);
    } finally {
        stopWaiting();
    }
}

// ---------- 发送请求 ----------
// Agent 模式：把每轮动作渲染成轨迹列表，方便看清「先放大再看」的过程
function renderTrace(trace) {
    els.agentTrace.innerHTML = '';
    (trace || []).forEach((s) => {
        const li = document.createElement('li');
        const bbox = s.bbox ? ` bbox=[${s.bbox.join(', ')}]` : '';
        const reason = s.reason ? ` — ${s.reason}` : '';
        li.textContent = `第 ${s.step} 轮：${s.action}${bbox}${reason}（${s.elapsed}s）`;
        els.agentTrace.appendChild(li);
    });
    els.agentTrace.hidden = trace?.length ? false : true;
}

els.sendBtn.addEventListener('click', async () => {
    const prompt = els.userPrompt.value.trim();
    const file = els.imageUpload.files[0];
    const agentMode = els.agentMode.checked;
    if (!prompt && !file) {
        showResponse('请输入文本或上传图片', true);
        return;
    }
    if (agentMode && (!prompt || !file)) {
        showResponse('视觉 Agent 模式需要同时提供图片和问题', true);
        return;
    }

    const form = new FormData();
    form.append('prompt', prompt);
    form.append('image_size', els.imageSize.value);
    if (file) form.append('image', file);

    els.sendBtn.disabled = true;
    els.startRecord.disabled = true;
    els.agentTrace.hidden = true;
    showResponse('…');
    startWaiting(agentMode ? 'Agent 正在决策与调用工具（最多 3 轮）' : '正在联合推理');
    try {
        const url = agentMode ? '/api/agent_query' : '/api/query';
        const res = await fetch(url, { method: 'POST', body: form });
        const data = await res.json();
        if (data.error) {
            showResponse(data.error, true);
            els.meta.textContent = '';
            return;
        }
        if (agentMode) {
            renderTrace(data.trace);
            showResponse(data.answer);
            els.meta.textContent =
                `Agent 总耗时 ${data.response_time}s · ${data.trace.length} 轮 · 结束原因 ${data.stop_reason}` +
                (data.note ? ` · ${data.note}` : '');
        } else {
            showResponse(data.response);
            els.meta.textContent = `模型推理 ${data.response_time}s · 图片尺寸 ${data.image_size || '未使用图片'}`;
        }
    } catch {
        showResponse('网络异常，请检查后端服务是否运行', true);
    } finally {
        stopWaiting();
        els.sendBtn.disabled = false;
        els.startRecord.disabled = false;
    }
});

checkStatus();

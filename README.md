# Lab 5：Qwen3-VL 多模态交互系统 + 视觉 Agent 延伸实验

课程实验提交仓库，包含两个项目：

| 目录 | 内容 | 端口 |
|---|---|---|
| `lab5/` | Lab 5 主实验：图片上传 + 语音输入 + 文本对话的多模态聊天应用 | Flask 5003 |
| `visual-agent-demo/` | 延伸实验：视觉工具调用（Visual Agent），在 Lab 5 基础上增加 ReAct 循环 | Flask 5001 |

两个应用共用同一个 llama-server（8080，Qwen3-VL-2B + mmproj）。

## 环境要求

- Python 3.11（本项目使用 conda 环境 `lab2-ext`，依赖见各目录 `requirements.txt`）
- llama.cpp（含 `llama-server`，macOS 可用 `brew install llama.cpp`）
- ffmpeg（Whisper 依赖）
- 模型文件（不随仓库提交，需自行下载放到本地目录，见 `start_llama.sh` 顶部路径）：
  - `Qwen3VL-2B-Instruct-Q4_K_M.gguf`（约 1056MB）
  - `mmproj-Qwen3VL-2B-Instruct-F16.gguf`（约 781MB）

## 快速开始

```bash
# 1. 启动主实验（自动拉起 llama-server + Flask 5003）
cd lab5
./start_app.sh

# 2. 启动延伸实验（复用 8080 的 llama-server，只起 Flask 5001）
cd ../visual-agent-demo
./start_app.sh
```

- 主实验页面：http://127.0.0.1:5003
- 延伸实验页面：http://127.0.0.1:5001

停止服务：

```bash
kill $(lsof -nP -iTCP:8080 -sTCP:LISTEN -t) $(lsof -nP -iTCP:5003 -sTCP:LISTEN -t) $(lsof -nP -iTCP:5001 -sTCP:LISTEN -t)
```

> 模型放在外置硬盘时，请先停 llama-server 再推出硬盘。

## 测试脚本

```bash
# 主实验（在 lab5/ 下执行）
python scripts/test_api.py                 # 图片上传 + 文本问答接口
python scripts/test_voice.py               # 语音识别（现场录音，5 句）
python scripts/test_voice.py --dir samples/voice   # 用样本音频批量测
python scripts/test_voice_flow.py          # 语音 + 图片联合流程
python scripts/test_size_options.py        # 四档图片尺寸性能
python scripts/test_size_options.py --cpu  # 纯 CPU 模式对照
python scripts/test_model_selection.py     # GPU / CPU 推理模式对比

# 延伸实验（在 visual-agent-demo/ 下执行）
python scripts/test_agent.py               # 6 题三组对照：tiny / small / Agent
```

## 关键结果

**主实验**
- GPU（Metal，`-ngl 99`）四档尺寸响应中位数：tiny 0.92s / small 1.89s / medium 2.89s / large 5.52s
- 纯 CPU 四档：2.01s / 6.07s / 13.66s / 24.72s；加速比 2.2× / 3.2× / 4.7× / 4.5×
- medium + GPU 2.89s，满足 ≤10 秒指标
- 语音平均识别率 88.9%（5 句样本，TTS 合成音频代理测试），低于 90% 目标，报告中如实说明
- 六类异常场景均有明确提示

**延伸实验**
- 6 道细粒度题准确率：普通 tiny 17%（1/6）、普通 small 67%（4/6）、视觉 Agent 83%（5/6）
- Agent 平均工具调用 2.0 轮，中位时延 25.65s；系统级失败率 17%（模型编造未注册工具 count）
- 结论：工具调用的收益来自「看得更清楚」而非「想得更久」；20×14 像素小牌子普通模式 large 档也答错，Agent 首轮 crop_zoom 即答对

## 报告与数据

| 文件 | 说明 |
|---|---|
| `lab5/Lab5_实验报告.docx` | 主实验报告（按课程空白样板填写） |
| `visual-agent-demo/Lab5延伸实验报告.docx` | 延伸实验报告 |
| `lab5/test_report.csv` | 主实验测试数据记录 |
| `visual-agent-demo/agent_report.csv` | 延伸实验 6 题对比数据 |
| `lab5/screenshots/` | 页面、多模态问答、错误提示截图 |
| `visual-agent-demo/screenshots/` | Agent 轨迹截图、原图与裁剪结果对照 |

## 说明

- `.env` 仅含本地地址、端口与模型名，无任何密钥，可公开提交
- 模型文件与 llama.cpp 二进制不包含在仓库内
- 测试脚本位于各项目的 `scripts/` 目录（与实验文档 2.1 节示例的根目录结构略有差异，脚本内路径按 `scripts/` 目录自适应）

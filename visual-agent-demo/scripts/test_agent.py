# -*- coding: utf-8 -*-
"""细粒度视觉问答对比：普通 tiny / 普通 small / 视觉 Agent

三组对照的目的，是把「分辨率收益」和「多轮决策收益」分开：
- tiny vs small 的差异 = 单纯提高输入分辨率带来的收益
- small vs Agent 的差异 = 在常用分辨率下，多轮工具调用的净效应
判定规则写死在 CASES 里，关键字匹配，可复算。
"""

import csv
import json
import os
import re
import time
from datetime import datetime

import requests

API = os.getenv("AGENT_API", "http://127.0.0.1:5001")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT, "agent_report.csv")

CASES = [
    {
        "name": "小字序列号", "image": "agent_label_hr.jpg",
        "question": "标签右下角的序列号是什么？", "expect": "SN-8842-7",
        "match": lambda s: "sn88427" in re.sub(r"[^0-9a-z]", "", s.lower()),
    },
    {
        "name": "局部小字电话", "image": "agent_label_hr.jpg",
        "question": "标签上的服务电话号码是多少？", "expect": "400-816-2277",
        "match": lambda s: "4008162277" in re.sub(r"\D", "", s),
    },
    {
        "name": "小目标计数", "image": "agent_buttons_hr.jpg",
        "question": "面板上有几个红色按钮？", "expect": "7 个",
        "match": lambda s: bool(re.search(r"7\s*个|七个|共\s*7|有\s*7|7\s*颗", s)),
    },
    {
        "name": "位置与颜色", "image": "agent_row.jpg",
        "question": "从左数第二个物体是什么颜色？", "expect": "蓝色",
        "match": lambda s: "蓝" in s,
    },
    {
        "name": "表格单元格", "image": "agent_table_hr.jpg",
        "question": "批次 A05 的产量（吨）是多少？", "expect": "93.2",
        "match": lambda s: "93.2" in s,
    },
    {
        "name": "微小标志读数", "image": "agent_badge_tiny.jpg",
        "question": "墙上小牌子里的数字是多少？", "expect": "37",
        "match": lambda s: bool(re.search(r"\b37\b|数字.{0,4}37|是\s*37", s)),
    },
]

SESSION = requests.Session()
SESSION.trust_env = False  # 本机请求绕开系统代理


def ask(path, image, question, size="small"):
    with open(os.path.join(ROOT, "samples", image), "rb") as f:
        start = time.time()
        r = SESSION.post(f"{API}{path}", data={"prompt": question, "image_size": size},
                         files={"image": f}, timeout=600)
    return r.json(), round(time.time() - start, 2)


def main():
    rows = []
    for case in CASES:
        print(f"\n===== {case['name']}：{case['question']}（期望 {case['expect']}）=====")
        tiny, t_tiny = ask("/api/query", case["image"], case["question"], size="tiny")
        small, t_small = ask("/api/query", case["image"], case["question"], size="small")
        agent, t_agent = ask("/api/agent_query", case["image"], case["question"])

        texts = {
            "tiny": tiny.get("response", tiny.get("error", "")),
            "small": small.get("response", small.get("error", "")),
            "agent": agent.get("answer", agent.get("error", "")),
        }
        oks = {k: case["match"](v) for k, v in texts.items()}
        steps = [s["action"] for s in agent.get("trace", [])]

        for label, key, tt in (("tiny", "tiny", t_tiny), ("small", "small", t_small),
                               ("Agent", "agent", t_agent)):
            print(f"  {label:<5}({tt}s, {'✓' if oks[key] else '✗'}): {texts[key][:80]}")
        print(f"  Agent 动作: {steps}  结束: {agent.get('stop_reason')}")

        rows.append({"case": case["name"], "question": case["question"], "expect": case["expect"],
                     "texts": texts, "oks": oks, "t_tiny": t_tiny, "t_small": t_small,
                     "t_agent": t_agent, "steps": len(steps), "actions": "->".join(steps),
                     "stop_reason": agent.get("stop_reason", "error")})

    n = len(rows)
    print("\n===== 汇总 =====")
    for key, label in (("tiny", "普通 tiny"), ("small", "普通 small"), ("agent", "视觉 Agent")):
        acc = sum(r["oks"][key] for r in rows) / n * 100
        tkey = {"tiny": "t_tiny", "small": "t_small", "agent": "t_agent"}[key]
        avg_t = sum(r[tkey] for r in rows) / n
        print(f"{label:<10} 正确 {sum(r['oks'][key] for r in rows)}/{n} = {acc:.0f}%   平均耗时 {avg_t:.2f}s")
    print(f"Agent 平均轮次 {sum(r['steps'] for r in rows) / n:.1f}")
    fail = sum(1 for r in rows if r["stop_reason"] in ("unknown_tool", "tool_error", "error"))
    print(f"Agent 失败率 {fail}/{n} = {fail / n * 100:.0f}%")

    with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["测试时间", "题型", "问题", "期望答案",
                    "tiny结果", "tiny正确", "tiny耗时s", "small结果", "small正确", "small耗时s",
                    "Agent结果", "Agent正确", "Agent耗时s", "工具轮次", "动作序列", "结束原因"])
        for r in rows:
            w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), r["case"], r["question"], r["expect"],
                        r["texts"]["tiny"], "是" if r["oks"]["tiny"] else "否", r["t_tiny"],
                        r["texts"]["small"], "是" if r["oks"]["small"] else "否", r["t_small"],
                        r["texts"]["agent"], "是" if r["oks"]["agent"] else "否", r["t_agent"],
                        r["steps"], r["actions"], r["stop_reason"]])
    print(f"已写入 {CSV_PATH}")

    with open(os.path.join(ROOT, "agent_runs", "last_eval.json"), "w", encoding="utf-8") as fp:
        json.dump(rows, fp, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Extract messages from Chatbox AI export file for local AI analysis."""

import json
import sys
from datetime import datetime
from pathlib import Path

# ========== 可自定义参数 ==========
EXPORT_DIR = Path(__file__).parent.parent / "knowledge"   # 导出文件所在目录
OUTPUT_DIR = Path(__file__).parent.parent / "knowledge"   # 输出目录
INCLUDE_ASSISTANT = True   # True = 同时提取 AI 回答, False = 只提取用户消息
MAX_LEN = 200               # 单条消息最大字符数（超出截断）
MAX_MSGS = 0                # 每个会话最多计入的消息数, 0 = 不限制
# ==================================


def truncate(text, max_len):
    if len(text) <= max_len:
        return text
    half = max_len // 2
    return text[:half] + f"...{len(text) - max_len} chars..." + text[-half:]


def fmt_ts(ts):
    if not ts:
        return ""
    dt = datetime.fromtimestamp(ts / 1000)
    return dt.strftime("%Y-%m-%d")


def get_export_files():
    return sorted(EXPORT_DIR.glob("chatbox-exported-data-*.json"), reverse=True)


def extract_text(msg):
    parts = msg.get("contentParts")
    if parts:
        texts = []
        for p in parts:
            if p.get("type") == "text":
                texts.append(p.get("text", ""))
        return "\n".join(texts)
    return msg.get("content", "")


def extract_messages(data):
    results = []
    sessions = data.get("chat-sessions-list", [])

    for session in sessions:
        sid = session["id"]
        name = session.get("name", "Untitled").strip()
        key = f"session:{sid}"
        session_data = data.get(key)

        if not session_data:
            continue

        messages = session_data.get("messages", [])
        msgs = []
        for msg in messages:
            role = msg.get("role")
            if role == "user" or (role == "assistant" and INCLUDE_ASSISTANT):
                text = extract_text(msg).strip()
                if text:
                    ts = fmt_ts(msg.get("timestamp"))
                    tag = "User" if role == "user" else "AI"
                    msgs.append((ts, tag, truncate(text, MAX_LEN)))

        if MAX_MSGS > 0:
            msgs = msgs[:MAX_MSGS]

        if msgs:
            results.append({"name": name, "messages": msgs})

    return results


def main():
    if len(sys.argv) > 1:
        filepath = Path(sys.argv[1])
    else:
        files = get_export_files()
        if not files:
            print(f"No export files found in {EXPORT_DIR}")
            return
        print("Available export files:")
        for i, f in enumerate(files, 1):
            print(f"  [{i}] {f.name}")
        print()
        choice = input("Select file (number): ").strip()
        filepath = files[int(choice) - 1]

    print(f"\nReading: {filepath.name}")

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    sessions = extract_messages(data)

    output_file = OUTPUT_DIR / "extracted_user_messages.txt"
    total_msgs = 0
    with open(output_file, "w", encoding="utf-8") as out:
        for s in sessions:
            out.write(f"=== {s['name']} ===\n")
            last_ts = None
            for i, (ts, tag, msg) in enumerate(s["messages"], 1):
                if ts and ts != last_ts:
                    out.write(f"{ts}\n")
                    last_ts = ts
                if INCLUDE_ASSISTANT:
                    out.write(f"{i} [{tag}] {msg}\n")
                else:
                    out.write(f"{i} {msg}\n")
            out.write("\n")
            total_msgs += len(s["messages"])

    mode = "user+AI" if INCLUDE_ASSISTANT else "user only"
    limit = f", max {MAX_MSGS}/session" if MAX_MSGS > 0 else ""
    print(f"Sessions: {len(sessions)}")
    print(f"Messages: {total_msgs} ({mode}{limit}, truncated: {MAX_LEN} chars)")
    print(f"Output: {output_file}")


if __name__ == "__main__":
    main()

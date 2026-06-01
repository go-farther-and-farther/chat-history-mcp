# -*- coding: utf-8 -*-
"""Extract messages from LM Studio conversation files for local AI analysis."""

import json
import sys
from datetime import datetime
from pathlib import Path

# ========== 可自定义参数 ==========
CONV_DIR = Path.home() / ".lmstudio" / "conversations"  # 对话文件目录
OUTPUT_DIR = Path(__file__).parent.parent / "knowledge"   # 输出目录
INCLUDE_ASSISTANT = True   # True = 同时提取 AI 回答, False = 只提取用户消息
MAX_LEN = 500               # 单条消息最大字符数（超出截断）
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


def extract_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if p.get("type") == "text":
                parts.append(p.get("text", ""))
        return "\n".join(parts)
    return ""


def extract_messages(filepath, root_dir):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    name = (data.get("name") or "Untitled").strip()
    created = fmt_ts(data.get("createdAt"))
    rel = filepath.parent.relative_to(root_dir)
    folder = str(rel) if str(rel) != "." else ""
    messages = data.get("messages", [])
    result = []

    for msg in messages:
        versions = msg.get("versions", [])
        if not versions:
            continue
        v = versions[0]
        role = v.get("role")
        if role == "user" or (role == "assistant" and INCLUDE_ASSISTANT):
            text = extract_text(v.get("content", "")).strip()
            if text:
                tag = "User" if role == "user" else "AI"
                result.append((tag, truncate(text, MAX_LEN)))

    if MAX_MSGS > 0:
        result = result[:MAX_MSGS]

    return name, created, result, folder


def main():
    files = sorted(CONV_DIR.rglob("*.conversation.json"))
    if not files:
        print(f"No conversation files found in {CONV_DIR}")
        return

    print(f"Found {len(files)} conversations")

    output_file = OUTPUT_DIR / "extracted_lmstudio_messages.txt"
    total_msgs = 0
    sessions_count = 0

    with open(output_file, "w", encoding="utf-8") as out:
        for f in files:
            try:
                name, created, msgs, folder = extract_messages(f, CONV_DIR)
                if msgs:
                    header = f"{folder}/{name}" if folder else name
                    out.write(f"=== {header} {created} ===\n")
                    for i, (tag, msg) in enumerate(msgs, 1):
                        if INCLUDE_ASSISTANT:
                            out.write(f"{i} [{tag}] {msg}\n")
                        else:
                            out.write(f"{i} {msg}\n")
                    out.write("\n")
                    total_msgs += len(msgs)
                    sessions_count += 1
            except Exception as e:
                print(f"  Error: {f.name}: {e}")

    mode = "user+AI" if INCLUDE_ASSISTANT else "user only"
    limit = f", max {MAX_MSGS}/session" if MAX_MSGS > 0 else ""
    print(f"Sessions: {sessions_count}")
    print(f"Messages: {total_msgs} ({mode}{limit}, truncated: {MAX_LEN} chars)")
    print(f"Output: {output_file}")


if __name__ == "__main__":
    main()

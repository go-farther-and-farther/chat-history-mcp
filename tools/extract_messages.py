# -*- coding: utf-8 -*-
"""Extract messages from LM Studio and Chatbox AI conversations for local AI analysis."""

import json
import re
import sys
from datetime import datetime
from pathlib import Path

# ========== 可自定义参数 ==========
LMSTUDIO_DIR = Path.home() / ".lmstudio" / "conversations"  # LM Studio 对话目录
CHATBOX_DIR = Path(__file__).parent.parent / "knowledge" / "chatbox"  # Chatbox 导出文件目录
OUTPUT_DIR = Path(__file__).parent.parent / "knowledge"      # 输出目录
INCLUDE_ASSISTANT = True   # True = 同时提取 AI 回答, False = 只提取用户消息
MAX_LEN = 500               # 单条消息最大字符数（超出截断）
MAX_MSGS = 0                # 每个会话最多计入的消息数, 0 = 不限制
# ==================================


def truncate(text, max_len):
    if len(text) <= max_len:
        return text
    half = max_len // 2
    return text[:half] + f"\n...{len(text) - max_len} chars...\n" + text[-half:]


def fmt_ts(ts):
    if not ts:
        return ""
    dt = datetime.fromtimestamp(ts / 1000)
    return dt.strftime("%Y-%m-%d")


def extract_text_parts(content):
    """Extract text from content (string or list of parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if p.get("type") == "text":
                parts.append(p.get("text", ""))
        return "\n".join(parts)
    return ""


def parse_lmstudio(filepath):
    """Parse LM Studio conversation file. Returns list of (header, ts, tag, text)."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    name = (data.get("name") or "Untitled").strip()
    created = fmt_ts(data.get("createdAt"))
    header = f"LMStudio/{name}"
    if created:
        header += f" {created}"

    results = []
    for msg in data.get("messages", []):
        versions = msg.get("versions", [])
        if not versions:
            continue
        v = versions[0]
        role = v.get("role")
        if role == "user" or (role == "assistant" and INCLUDE_ASSISTANT):
            text = extract_text_parts(v.get("content", "")).strip()
            # LMStudio assistant messages store content in steps
            if not text and role == "assistant":
                for step in v.get("steps", []):
                    if step.get("type") != "contentBlock":
                        continue
                    step_text = ""
                    for part in step.get("content", []):
                        if part.get("type") == "text":
                            step_text += part.get("text", "")
                    # Skip thinking steps
                    if step_text.lstrip().startswith(("Thinking Process", "Here's a thinking process")):
                        continue
                    text += step_text
                text = text.strip()
            if text:
                tag = "User" if role == "user" else "AI"
                results.append((header, "", tag, text))
    return results


def parse_chatbox(filepath):
    """Parse Chatbox export file. Returns list of (header, ts, tag, text)."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = []
    for session in data.get("chat-sessions-list", []):
        sid = session["id"]
        name = session.get("name", "Untitled").strip()
        key = f"session:{sid}"
        session_data = data.get(key)
        if not session_data:
            continue

        header = f"Chatbox/{name}"
        for msg in session_data.get("messages", []):
            role = msg.get("role")
            if role == "user" or (role == "assistant" and INCLUDE_ASSISTANT):
                text = ""
                parts = msg.get("contentParts")
                if parts:
                    texts = [p.get("text", "") for p in parts if p.get("type") == "text"]
                    text = "\n".join(texts)
                else:
                    text = msg.get("content", "")
                text = text.strip()
                if text:
                    ts = fmt_ts(msg.get("timestamp"))
                    tag = "User" if role == "user" else "AI"
                    results.append((header, ts, tag, text))
    return results


def main():
    all_results = []

    # Scan LM Studio conversations
    if LMSTUDIO_DIR.exists():
        lm_files = sorted(LMSTUDIO_DIR.rglob("*.conversation.json"))
        print(f"LM Studio: found {len(lm_files)} conversations")
        for f in lm_files:
            try:
                msgs = parse_lmstudio(f)
                if msgs:
                    if MAX_MSGS > 0:
                        msgs = msgs[:MAX_MSGS]
                    all_results.extend(msgs)
            except Exception as e:
                print(f"  Error: {f.name}: {e}")
    else:
        print(f"LM Studio dir not found: {LMSTUDIO_DIR}")

    # Scan Chatbox exports
    if CHATBOX_DIR.exists():
        cb_files = sorted(CHATBOX_DIR.glob("chatbox-exported-data-*.json"), reverse=True)
        print(f"Chatbox: found {len(cb_files)} export files")
        for f in cb_files:
            try:
                msgs = parse_chatbox(f)
                if msgs:
                    if MAX_MSGS > 0:
                        msgs = msgs[:MAX_MSGS]
                    all_results.extend(msgs)
            except Exception as e:
                print(f"  Error: {f.name}: {e}")
    else:
        print(f"Chatbox dir not found: {CHATBOX_DIR}")

    if not all_results:
        print("No messages extracted.")
        return

    # Group by header for output
    output_file = OUTPUT_DIR / "extracted_messages.txt"
    total_msgs = 0
    sessions_count = 0

    with open(output_file, "w", encoding="utf-8") as out:
        current_header = None
        msg_idx = 0
        for header, ts, tag, text in all_results:
            if header != current_header:
                if current_header is not None:
                    out.write("\n")
                out.write(f"=== {header} ===\n")
                current_header = header
                msg_idx = 0
                sessions_count += 1
            msg_idx += 1
            total_msgs += 1
            text = re.sub(r"\n{2,}", "\n", text.replace("\r", ""))
            text = truncate(text, MAX_LEN)
            prefix = f"{ts} " if ts else ""
            if INCLUDE_ASSISTANT:
                out.write(f"{prefix}{msg_idx} [{tag}] {text}\n")
            else:
                out.write(f"{prefix}{msg_idx} {text}\n")

    mode = "user+AI" if INCLUDE_ASSISTANT else "user only"
    limit = f", max {MAX_MSGS}/session" if MAX_MSGS > 0 else ""
    print(f"\nSessions: {sessions_count}")
    print(f"Messages: {total_msgs} ({mode}{limit}, truncated: {MAX_LEN} chars)")
    print(f"Output: {output_file}")


if __name__ == "__main__":
    main()

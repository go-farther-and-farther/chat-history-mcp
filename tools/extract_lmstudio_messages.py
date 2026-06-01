# -*- coding: utf-8 -*-
"""Extract user messages from LM Studio conversation files for local AI analysis."""

import json
import sys
from datetime import datetime
from pathlib import Path

CONV_DIR = Path.home() / ".lmstudio" / "conversations"
MAX_LEN = 200


def truncate(text, max_len):
    if len(text) <= max_len:
        return text
    if len(text) > 200:
        return text[:100] + f"...{len(text) - 100} chars..." + text[-200:]
    return text[:max_len] + f"+{len(text) - max_len}"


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


def extract_user_messages(filepath, root_dir):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    name = (data.get("name") or "Untitled").strip()
    created = fmt_ts(data.get("createdAt"))
    rel = filepath.parent.relative_to(root_dir)
    folder = str(rel) if str(rel) != "." else ""
    messages = data.get("messages", [])
    user_msgs = []

    for msg in messages:
        versions = msg.get("versions", [])
        if not versions:
            continue
        v = versions[0]
        if v.get("role") != "user":
            continue
        text = extract_text(v.get("content", "")).strip()
        if text:
            user_msgs.append(truncate(text, MAX_LEN))

    return name, created, user_msgs, folder


def main():
    files = sorted(CONV_DIR.rglob("*.conversation.json"))
    if not files:
        print(f"No conversation files found in {CONV_DIR}")
        return

    print(f"Found {len(files)} conversations")

    output_file = Path(__file__).parent.parent / "knowledge" / "extracted_lmstudio_messages.txt"
    total_msgs = 0
    sessions_count = 0

    with open(output_file, "w", encoding="utf-8") as out:
        for f in files:
            try:
                name, created, user_msgs, folder = extract_user_messages(f, CONV_DIR)
                if user_msgs:
                    header = f"{folder}/{name}" if folder else name
                    out.write(f"=== {header} {created} ===\n")
                    for i, msg in enumerate(user_msgs, 1):
                        out.write(f"{i} {msg}\n")
                    out.write("\n")
                    total_msgs += len(user_msgs)
                    sessions_count += 1
            except Exception as e:
                print(f"  Error: {f.name}: {e}")

    print(f"Sessions with messages: {sessions_count}")
    print(f"User messages: {total_msgs} (truncated: {MAX_LEN} chars)")
    print(f"Output: {output_file}")


if __name__ == "__main__":
    main()

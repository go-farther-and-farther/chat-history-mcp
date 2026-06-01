# -*- coding: utf-8 -*-
"""Extract user messages from Chatbox AI export file for local AI analysis."""

import json
import sys
from datetime import datetime
from pathlib import Path

EXPORT_DIR = Path(__file__).parent.parent / "knowledge"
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


def extract_user_messages(data):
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
        user_msgs = []
        for msg in messages:
            if msg.get("role") != "user":
                continue
            text = extract_text(msg).strip()
            if text:
                ts = fmt_ts(msg.get("timestamp"))
                user_msgs.append((ts, truncate(text, MAX_LEN)))

        if user_msgs:
            results.append({"name": name, "messages": user_msgs})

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

    sessions = extract_user_messages(data)

    output_file = Path(__file__).parent.parent / "knowledge" / "extracted_user_messages.txt"
    total_msgs = 0
    with open(output_file, "w", encoding="utf-8") as out:
        for s in sessions:
            out.write(f"=== {s['name']} ===\n")
            last_ts = None
            for i, (ts, msg) in enumerate(s["messages"], 1):
                if ts and ts != last_ts:
                    out.write(f"{ts}\n")
                    last_ts = ts
                out.write(f"{i} {msg}\n")
            out.write("\n")
            total_msgs += len(s["messages"])

    print(f"Sessions: {len(sessions)}")
    print(f"User messages: {total_msgs}")
    print(f"Output: {output_file}")


if __name__ == "__main__":
    main()

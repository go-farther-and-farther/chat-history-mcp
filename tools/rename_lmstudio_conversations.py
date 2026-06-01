# -*- coding: utf-8 -*-
"""Rename LM Studio conversation files from timestamps to Chinese names."""

import json
import re
from pathlib import Path

CONV_DIR = Path.home() / ".lmstudio" / "conversations"


def safe_filename(name: str) -> str:
    """Remove invalid filename characters."""
    return re.sub(r'[\\/:*?"<>|]', '_', name).strip()[:100]


def main():
    if not CONV_DIR.exists():
        print(f"Directory not found: {CONV_DIR}")
        return

    files = sorted(CONV_DIR.glob("*.conversation.json"))
    if not files:
        print("No conversation files found.")
        return

    print(f"Found {len(files)} conversations")

    renamed = 0
    skipped = 0
    for f in files:
        try:
            with open(f, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            name = (data.get("name") or "").strip()
            if not name:
                skipped += 1
                continue

            new_name = safe_filename(name) + ".conversation.json"
            new_path = f.parent / new_name

            if new_path == f:
                skipped += 1
                continue
            if new_path.exists():
                skipped += 1
                continue

            f.rename(new_path)
            renamed += 1
        except Exception as e:
            print(f"  Error: {f.name}: {e}")

    print(f"Renamed: {renamed}, Skipped: {skipped}")


if __name__ == "__main__":
    main()

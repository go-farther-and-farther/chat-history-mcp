# -*- coding: utf-8 -*-
"""Copy LM Studio conversation JSON files into the knowledge directory."""

import shutil
from pathlib import Path

CONV_DIR = Path.home() / ".lmstudio" / "conversations"
KNOWLEDGE_DIR = Path(__file__).parent.parent / "knowledge" / "lmstudio"


def main():
    if not CONV_DIR.exists():
        print(f"LM Studio conversations directory not found: {CONV_DIR}")
        return

    files = sorted(CONV_DIR.glob("*/*.conversation.json"))
    if not files:
        print(f"No .conversation.json files found in {CONV_DIR}")
        return

    KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)

    copied = 0
    skipped = 0
    for f in files:
        rel = f.relative_to(CONV_DIR)
        dest = KNOWLEDGE_DIR / str(rel).replace("/", "_").replace("\\", "_")
        if dest.exists() and dest.stat().st_mtime >= f.stat().st_mtime:
            skipped += 1
            continue
        shutil.copy2(f, dest)
        copied += 1

    print(f"Found {len(files)} conversations")
    print(f"Copied: {copied}, Skipped (up to date): {skipped}")
    print(f"Target: {KNOWLEDGE_DIR}")


if __name__ == "__main__":
    main()

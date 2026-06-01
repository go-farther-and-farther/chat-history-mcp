# -*- coding: utf-8 -*-
"""Local AI Agent with tool calling and RAG support.

A configurable local AI agent that uses RAG (Retrieval-Augmented Generation)
to answer questions based on a knowledge base of text/markdown/JSON files.

Supports:
- Hybrid search: keyword matching + semantic embeddings
- Topic-aware chunking for structured documents
- Tool calling with loop guard
- Configurable via config.yaml and CLI arguments
- Direct JSON parsing (Chatbox AI / LM Studio exports)

Usage:
    python agent.py                     # run with defaults
    python agent.py --dir ./my_docs     # custom knowledge directory
    python agent.py --config my.yaml    # custom config file
    python agent.py --model gpt-4       # specify model
"""

import argparse
import hashlib
import json
import re
import sys
import numpy as np
from pathlib import Path
from openai import OpenAI

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# === Config ===
DEFAULTS = {
    "api_base": "http://127.0.0.1:1234/v1",
    "chat_model": None,
    "embed_model": "text-embedding-bge-small-zh-v1.5",
    "knowledge_dir": "knowledge",
    "chunk_size": 500,
    "chunk_overlap": 50,
    "include_assistant": False,
    "top_k": 3,
    "max_iterations": 3,
    "vector_weight": 1,
    "bm25_weight": 1,
    "system_prompt": None,
}


def load_config(config_path=None):
    """Load config from YAML file, falling back to defaults."""
    if config_path and Path(config_path).exists():
        try:
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except ImportError:
            print("\033[33m[Config] PyYAML not installed, using defaults\033[0m")
        except Exception as e:
            print(f"\033[33m[Config] Error loading {config_path}: {e}\033[0m")
    default_path = Path(__file__).parent / "config.yaml"
    if default_path.exists():
        try:
            import yaml
            with open(default_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception:
            pass
    return {}


def parse_args():
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Local AI Agent with RAG")
    parser.add_argument("--config", type=str, help="Path to config.yaml")
    parser.add_argument("--dir", type=str, help="Knowledge base directory")
    parser.add_argument("--model", type=str, help="Chat model name")
    parser.add_argument("--api-base", type=str, help="LM Studio API base URL")
    parser.add_argument("--chunk-size", type=int, help="Chunk size for RAG")
    parser.add_argument("--include-assistant", action="store_true", help="Index AI responses too")
    return parser.parse_args()


def build_config(cli_overrides=None):
    """Merge defaults < config file < CLI overrides."""
    file_cfg = load_config()
    cfg = dict(DEFAULTS)
    cfg.update({k: v for k, v in file_cfg.items() if v is not None})
    if cli_overrides:
        cfg.update(cli_overrides)

    base = Path(__file__).parent
    cfg["knowledge_dir"] = Path(cfg["knowledge_dir"])
    if not cfg["knowledge_dir"].is_absolute():
        cfg["knowledge_dir"] = base / cfg["knowledge_dir"]

    return cfg


# Module-level config (safe for imports, no argparse)
cfg = build_config()

API_BASE = cfg["api_base"]
CHAT_MODEL = cfg["chat_model"]
EMBED_MODEL = cfg["embed_model"]
KNOWLEDGE_DIR = cfg["knowledge_dir"]
CHUNK_SIZE = cfg["chunk_size"]
CHUNK_OVERLAP = cfg["chunk_overlap"]
INCLUDE_ASSISTANT = cfg["include_assistant"]
TOP_K = cfg["top_k"]
MAX_ITERATIONS = cfg["max_iterations"]

client = OpenAI(base_url=API_BASE, api_key="not-needed")

# === RAG: Vector Store ===
class VectorStore:
    def __init__(self):
        self.chunks = []
        self.vectors = None
        self._vec_parts = []  # temp list for building vectors during load

    def _embed(self, texts):
        try:
            resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
            return [d.embedding for d in resp.data]
        except Exception as e:
            print(f"\033[31m[RAG] Embedding failed: {e}\033[0m")
            return None

    def _split(self, text, source):
        """Split by '=== topic ===' headers. Each chunk keeps its header for context."""
        parts = re.split(r'(=== .+ ===)', text)
        chunks = []
        header = ""
        for part in parts:
            if re.match(r'=== .+ ===', part):
                header = part.strip()
                continue
            body = part.strip()
            if not body:
                continue
            if len(body) <= CHUNK_SIZE:
                chunk_text = f"{header}\n{body}" if header else body
                chunks.append((chunk_text, source))
            else:
                for i in range(0, len(body), CHUNK_SIZE - CHUNK_OVERLAP):
                    piece = body[i:i + CHUNK_SIZE].strip()
                    if piece:
                        chunk_text = f"{header}\n{piece}" if header else piece
                        chunks.append((chunk_text, source))
        return chunks

    def _extract_text(self, content):
        """Extract text from content (string or contentParts list)."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [p.get("text", "") for p in content if p.get("type") == "text"]
            return "\n".join(parts)
        return ""

    @staticmethod
    def _is_noise(text):
        """Check if text is noise (code, HTML, system prompts, short messages, etc.)."""
        t = text.strip()
        if not t or len(t) < 5:
            return True
        # HTML / code blocks
        if t.startswith(("<!", "<html", "<div", "<span", "<script", "```", "import ", "from ", "def ", "class ")):
            return True
        # High ratio of code chars
        code_chars = sum(c in "{}<>();=/\\" for c in t[:500])
        if code_chars / max(len(t[:500]), 1) > 0.15:
            return True
        # System prompts / meta
        if t.startswith(("SYSTEM", "\"SYSTEM", "You are a helpful")):
            return True
        return False

    @staticmethod
    def _truncate(text, max_len=500):
        """Truncate long messages, keeping head and tail."""
        if len(text) <= max_len:
            return text
        half = max_len // 2
        return text[:half] + f"...{len(text) - max_len} chars..." + text[-half:]

    def _filter_msgs(self, msgs):
        """Filter out noise messages from a list, truncate long ones."""
        return [(tag, self._truncate(text)) for tag, text in msgs if not self._is_noise(text)]

    def _parse_chatbox_json(self, data):
        """Parse Chatbox export JSON into === topic === text."""
        sections = []
        for session in data.get("chat-sessions-list", []):
            sid = session["id"]
            name = session.get("name", "").strip()
            sdata = data.get(f"session:{sid}")
            if not sdata:
                continue
            msgs = []
            for m in sdata.get("messages", []):
                role = m.get("role")
                if role == "user" or (role == "assistant" and INCLUDE_ASSISTANT):
                    text = self._extract_text(m.get("contentParts", m.get("content", ""))).strip()
                    if text:
                        tag = "User" if role == "user" else "AI"
                        msgs.append((tag, text))
            msgs = self._filter_msgs(msgs)
            if msgs:
                header = f"=== {name} ==="
                body = "\n".join(f"{i+1} [{tag}] {text}" for i, (tag, text) in enumerate(msgs))
                sections.append(f"{header}\n{body}")
        return sections

    def _parse_lmstudio_json(self, data):
        """Parse LM Studio conversation JSON into === topic === text."""
        name = (data.get("name") or "").strip()
        created = data.get("createdAt")
        ts = ""
        if created:
            from datetime import datetime
            ts = datetime.fromtimestamp(created / 1000).strftime("%Y-%m-%d")
        header = f"=== {name} {ts} ===".strip()
        msgs = []
        for msg in data.get("messages", []):
            versions = msg.get("versions", [])
            if not versions:
                continue
            v = versions[0]
            role = v.get("role")
            if role == "user" or (role == "assistant" and INCLUDE_ASSISTANT):
                text = self._extract_text(v.get("content", "")).strip()
                if text:
                    tag = "User" if role == "user" else "AI"
                    msgs.append((tag, text))
        msgs = self._filter_msgs(msgs)
        if msgs:
            body = "\n".join(f"{i+1} [{tag}] {text}" for i, (tag, text) in enumerate(msgs))
            return [f"{header}\n{body}"]
        return []

    def _load_json_file(self, filepath):
        """Load a JSON file, auto-detect format, return list of section strings."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "chat-sessions-list" in data:
            return self._parse_chatbox_json(data)
        if "messages" in data and isinstance(data.get("messages"), list):
            return self._parse_lmstudio_json(data)
        return []

    def _file_hash(self, filepath):
        """Compute MD5 hash of file content."""
        h = hashlib.md5()
        h.update(filepath.read_bytes())
        return h.hexdigest()

    def _load_cache(self, cache_dir):
        """Load cache metadata and vectors."""
        meta_path = cache_dir / "meta.json"
        if not meta_path.exists():
            return {}
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_cache(self, cache_dir, meta):
        """Save cache metadata."""
        cache_dir.mkdir(parents=True, exist_ok=True)
        with open(cache_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)

    def load(self, directory=None):
        directory = directory or KNOWLEDGE_DIR
        if not directory.exists():
            print(f"\033[33m[RAG]\033[0m Knowledge dir not found: {directory}")
            return
        patterns = ["*.txt", "*.md", "*.json", "*/*.txt", "*/*.md", "*/*.json"]
        files = []
        for p in patterns:
            files.extend(directory.glob(p))
        if not files:
            print(f"\033[33m[RAG]\033[0m No .txt/.md/.json files in {directory}")
            return

        cache_dir = directory / ".rag_cache"
        cache_meta = self._load_cache(cache_dir)

        self.chunks = []
        self.vectors = None
        cached_count = 0
        new_count = 0
        print(f"\033[33m[RAG]\033[0m Loading {len(files)} files...", end="", flush=True)

        for f in files:
            fhash = self._file_hash(f)
            cache_key = str(f.relative_to(directory))
            cached = cache_meta.get(cache_key)

            if cached and cached.get("hash") == fhash:
                # Cache hit: reuse chunks and vectors
                self.chunks.extend([(c, f.name) for c in cached["chunks"]])
                vec_path = cache_dir / f"{fhash}.npy"
                if vec_path.exists():
                    vecs = np.load(vec_path)
                    self._vec_parts.append(vecs)
                    cached_count += 1
                    continue

            # Cache miss: chunk and embed
            if f.suffix == ".json":
                sections = self._load_json_file(f)
                file_chunks = []
                for sec in sections:
                    file_chunks.extend(self._split(sec, f.name))
            else:
                text = f.read_text(encoding="utf-8", errors="ignore")
                file_chunks = self._split(text, f.name)

            if not file_chunks:
                continue

            self.chunks.extend(file_chunks)
            texts = [c[0] for c in file_chunks]
            file_vecs = []
            batch = 64
            for i in range(0, len(texts), batch):
                vecs = self._embed(texts[i:i + batch])
                if vecs is None:
                    print(f"\033[31m\n[RAG] Aborting load — embedding service unavailable\033[0m")
                    self.chunks = []
                    return
                file_vecs.extend(vecs)

            vec_array = np.array(file_vecs, dtype=np.float32)
            norms = np.linalg.norm(vec_array, axis=1, keepdims=True)
            vec_array = vec_array / np.clip(norms, 1e-8, None)

            # Save to cache
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(cache_dir / f"{fhash}.npy", vec_array)
            cache_meta[cache_key] = {
                "hash": fhash,
                "chunks": [c[0] for c in file_chunks],
            }

            self._vec_parts.append(vec_array)
            new_count += 1

        if not self.chunks:
            print(" no chunks")
            return

        # Combine all vectors
        if self._vec_parts:
            self.vectors = np.vstack(self._vec_parts)
        else:
            self.vectors = None
        self._vec_parts = []

        self._save_cache(cache_dir, cache_meta)
        status = f" {len(self.chunks)} chunks"
        if cached_count > 0:
            status += f" ({cached_count} cached, {new_count} new)"
        print(f"\033[32m ✓ {status} indexed\033[0m")

    def search(self, query, top_k=TOP_K):
        if self.vectors is None:
            return []
        vec = self._embed([query])
        if vec is None:
            return []
        q_vec = np.array(vec[0], dtype=np.float32)
        q_vec = q_vec / np.linalg.norm(q_vec)
        scores = self.vectors @ q_vec
        top_idx = np.argsort(scores)[-top_k:][::-1]
        results = []
        for i in top_idx:
            text, source = self.chunks[i]
            results.append({"text": text, "source": source, "score": float(scores[i])})
        return results

store = VectorStore()

# === BM25 Search (jieba + BM25Okapi) ===
class BM25Search:
    def __init__(self):
        self.chunks = []
        self.bm25 = None
        self.tokenized_corpus = []

    def load(self, store):
        import jieba
        from rank_bm25 import BM25Okapi
        self.chunks = store.chunks
        self.tokenized_corpus = [list(jieba.cut(text)) for text, _ in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query, top_k=10):
        import jieba
        if self.bm25 is None or not self.chunks:
            return []
        tokenized_query = list(jieba.cut(query))
        scores = self.bm25.get_scores(tokenized_query)
        top_idx = np.argsort(scores)[::-1][:top_k]
        results = []
        seen = set()
        for i in top_idx:
            if scores[i] <= 0:
                break
            text, source = self.chunks[i]
            body = text.split("\n", 1)[-1] if "\n" in text else text
            key = body[:80]
            if key not in seen:
                seen.add(key)
                results.append({"text": text, "source": source, "score": float(scores[i])})
        return results

kw_search = BM25Search()

# Session dedup: track returned chunks
_seen_keys: set = set()


def _normalize(results):
    """Min-Max normalize scores to [0, 1]."""
    if not results:
        return results
    scores = [r["score"] for r in results]
    min_s, max_s = min(scores), max(scores)
    if max_s == min_s:
        for r in results:
            r["score"] = 1.0
    else:
        for r in results:
            r["score"] = (r["score"] - min_s) / (max_s - min_s)
    return results


# === Tools ===
def search_docs(query: str, top_k: int = 10, mode: str = "hybrid") -> str:
    """Search the knowledge base. Modes: hybrid, keyword, semantic."""
    top_k = max(1, min(top_k, 30))
    RRF_K = 5

    def _body(t): return t.split("\n", 1)[-1] if "\n" in t else t

    if mode == "keyword":
        results = kw_search.search(query, top_k)
    elif mode == "semantic":
        results = store.search(query, top_k)
    else:
        # Reciprocal Rank Fusion: score = Σ (weight / (k + rank))
        bm25_w = cfg.get("bm25_weight", 1)
        vector_w = cfg.get("vector_weight", 1)
        fetch = top_k * 3
        kw_results = kw_search.search(query, fetch)
        sem_results = store.search(query, fetch)

        doc_map = {}
        for rank, r in enumerate(kw_results):
            key = _body(r["text"])[:80]
            if key not in doc_map:
                doc_map[key] = {"text": r["text"], "source": r["source"], "score": 0, "kw": r["score"], "sem": 0}
            doc_map[key]["score"] += bm25_w / (RRF_K + rank)
        for rank, r in enumerate(sem_results):
            key = _body(r["text"])[:80]
            if key in doc_map:
                doc_map[key]["sem"] = r["score"]
            else:
                doc_map[key] = {"text": r["text"], "source": r["source"], "score": 0, "kw": 0, "sem": r["score"]}
            doc_map[key]["score"] += vector_w / (RRF_K + rank)

        # Filter: remove semantic-only results with weak cosine scores
        doc_map = {k: v for k, v in doc_map.items()
                   if v["kw"] > 0 or v["sem"] >= 0.5}

        results = sorted(doc_map.values(), key=lambda x: x["score"], reverse=True)

    # Dedup: filter out chunks already returned in this session
    seen_count = 0
    new_results = []
    for r in results:
        key = _body(r["text"])[:80]
        if key in _seen_keys:
            seen_count += 1
        else:
            _seen_keys.add(key)
            new_results.append(r)
        if len(new_results) >= top_k:
            break
    results = new_results

    if not results:
        if seen_count > 0:
            return f"All {seen_count} relevant results have been returned in previous searches. Try different keywords."
        return "No relevant documents found."

    output = "\n---\n".join(f"[{r['source']}] {r['text']}" for r in results)
    if seen_count > 0:
        output += f"\n---\n({seen_count} results already shown in previous searches, skipped)"
    return output

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search the local knowledge base. Contains user inputs from LM Studio and Chatbox AI conversations. Use hybrid mode (default) for best results — combines keyword matching and semantic understanding. Only use keyword mode if hybrid misses exact terms, or semantic mode if hybrid misses conceptual matches. Try different queries with hybrid mode for better coverage.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search keywords or question"},
                    "top_k": {"type": "integer", "description": "Number of results to return (1-30, default 10)"},
                    "mode": {"type": "string", "enum": ["hybrid", "keyword", "semantic"], "description": "Search mode: hybrid (default, BM25+semantic weighted), keyword (exact match), semantic (meaning-based)"}
                },
                "required": ["query"]
            }
        }
    }
]

TOOL_MAP = {
    "search_docs": search_docs,
}

# === Agent Loop ===
def detect_model():
    global CHAT_MODEL
    if CHAT_MODEL:
        return
    models = client.models.list()
    skip = {"embed", "embedding", "nomic"}
    for m in models.data:
        if not any(s in m.id.lower() for s in skip):
            CHAT_MODEL = m.id
            break
    if not CHAT_MODEL:
        CHAT_MODEL = models.data[0].id
    print(f"\033[33m[Model]\033[0m {CHAT_MODEL}")

def chat(messages):
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        max_tokens=8192,
        extra_body={"reasoning": True},
    )
    return resp.choices[0].message

def _msg_to_dict(msg):
    """Convert OpenAI message object to dict for safe serialization."""
    d = {"role": msg.role, "content": msg.content}
    if msg.tool_calls:
        d["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments}
            }
            for tc in msg.tool_calls
        ]
    return d

def run_agent(user_input, messages=None):
    if messages is None:
        messages = []
    messages.append({"role": "user", "content": user_input})

    for _ in range(MAX_ITERATIONS):
        msg = chat(messages)
        messages.append(_msg_to_dict(msg))

        # Show thinking content if present
        reasoning = getattr(msg, "reasoning_content", None)
        if reasoning:
            think_preview = reasoning.replace("\n", " ")[:200]
            print(f"  \033[90m[think] {think_preview}...\033[0m")

        if not msg.tool_calls:
            return msg.content, messages

        for tc in msg.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments)
            args_str = ", ".join(f"{k}={v!r}" for k, v in args.items())
            print(f"  \033[36m{name}\033[0m({args_str})")
            try:
                result = TOOL_MAP[name](**args)
            except Exception as e:
                result = f"Tool error: {e}"
                print(f"  \033[31m→ {result}\033[0m")
            else:
                preview = result.replace("\n", " ")[:150]
                print(f"  \033[90m→ {preview}\033[0m")
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result
            })

    return "Max tool call iterations reached. Please simplify your question.", messages

def print_banner():
    print("\033[1;36m" + "=" * 50 + "\033[0m")
    print("\033[1;36m  Local AI Agent\033[0m")
    print("\033[1;36m" + "=" * 50 + "\033[0m")

def print_help():
    print("\033[90m  /rag <dir>  Load knowledge base from directory")
    print("  /clear      Clear conversation history")
    print("  /model      Re-detect available model")
    print("  /quit       Exit\033[0m")
    print("\033[1;36m" + "-" * 50 + "\033[0m")

def main():
    global cfg, API_BASE, CHAT_MODEL, EMBED_MODEL, KNOWLEDGE_DIR
    global CHUNK_SIZE, CHUNK_OVERLAP, INCLUDE_ASSISTANT, TOP_K, MAX_ITERATIONS, client

    # Parse CLI args and rebuild config
    cli = parse_args()
    cli_overrides = {k: v for k, v in vars(cli).items() if v is not None and k != "config"}
    cfg = build_config(cli_overrides)
    API_BASE = cfg["api_base"]
    CHAT_MODEL = cfg["chat_model"]
    EMBED_MODEL = cfg["embed_model"]
    KNOWLEDGE_DIR = cfg["knowledge_dir"]
    CHUNK_SIZE = cfg["chunk_size"]
    CHUNK_OVERLAP = cfg["chunk_overlap"]
    INCLUDE_ASSISTANT = cfg["include_assistant"]
    TOP_K = cfg["top_k"]
    MAX_ITERATIONS = cfg["max_iterations"]
    client = OpenAI(base_url=API_BASE, api_key="not-needed")

    print_banner()
    detect_model()

    # Load RAG if knowledge dir exists
    if KNOWLEDGE_DIR.exists():
        store.load()
        kw_search.load(store)
    else:
        KNOWLEDGE_DIR.mkdir(exist_ok=True)
        print(f"\033[33m[RAG]\033[0m Created {KNOWLEDGE_DIR}")
        print("\033[33m[RAG]\033[0m Put .txt/.md/.json files there, restart to index")

    print_help()

    chunk_count = len(store.chunks)

    # Use custom system prompt from config, or built-in default
    if cfg.get("system_prompt"):
        system_content = cfg["system_prompt"]
    else:
        system_content = (
            f"You are a local knowledge base assistant.\n"
            f"Knowledge base loaded: {chunk_count} chunks.\n\n"
            "Knowledge base content:\n"
            "- Documents in text/markdown/JSON format, split by topic headers ('=== topic ===')\n"
            "- Each chunk contains a topic header followed by numbered entries\n"
            "- The knowledge base may contain chat logs, notes, articles, or other documents\n\n"
            "Rules:\n"
            "1. Call search_docs before answering, up to 5 times with different keywords\n"
            "2. Set top_k = 5 (5 searches x 5 results x 500 chars = 12500 chars, sufficient coverage)\n"
            "3. Answer based on search results, cite evidence from the text\n"
            "4. Be concise and specific"
        )
    messages = [{"role": "system", "content": system_content}]
    while True:
        try:
            user_input = input("\033[1;32m> \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input:
            continue
        if user_input == "/quit":
            break
        if user_input == "/clear":
            messages = [messages[0]]
            _seen_keys.clear()
            print("\033[33mHistory cleared.\033[0m")
            continue
        if user_input == "/model":
            CHAT_MODEL = None
            detect_model()
            continue
        if user_input.startswith("/rag "):
            d = user_input[5:].strip()
            store.load(Path(d))
            continue

        print("\033[90m  Thinking...\033[0m", end="", flush=True)
        reply, messages = run_agent(user_input, messages)
        print("\r\033[K", end="")
        print(f"\n\033[1;37m{reply}\033[0m")

if __name__ == "__main__":
    main()

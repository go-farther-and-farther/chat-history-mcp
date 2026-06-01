# Architecture

Technical documentation for chat-history-mcp.

## Project Structure

```
chat-history-mcp/
├── mcp_server.py          # MCP server (main entry for LM Studio)
├── agent.py               # Standalone CLI agent + core search components
├── config.example.yaml    # Configuration template
├── requirements.txt       # Python dependencies
├── knowledge/             # Knowledge base directory
│   ├── *.txt / *.md       # Manually added documents
│   ├── chatbox/           # Chatbox AI export files
│   └── .rag_cache/        # Embedding cache (auto-generated)
├── tools/
│   ├── extract_messages.py        # Unified extraction script
│   ├── extract_lmstudio_messages.py
│   ├── extract_chatbox_messages.py
│   └── sync_lmstudio_conversations.py
└── docs/
    └── ARCHITECTURE.md    # This file
```

## Core Components

### VectorStore (`agent.py`)

Handles document loading, chunking, embedding, and semantic search.

**Load pipeline:**
1. Scan `knowledge/` for `.txt`, `.md`, `.json` files
2. Split by `=== topic ===` headers, then chunk with overlap (`chunk_size` / `chunk_overlap`)
3. Embed each chunk via the embedding model (batch of 64)
4. L2-normalize vectors, cache to `.rag_cache/` (MD5-based invalidation)

**Search:**
- Embed query → cosine similarity against all chunk vectors → return top-k

**JSON parsing:**
- Chatbox: `chat-sessions-list` + `session:{id}` structure
- LM Studio: `messages[].versions[0]` structure
- Both: noise filtering (code, HTML, system prompts) + truncation

### BM25Search (`agent.py`)

Keyword search using jieba tokenization + BM25Okapi.

- Tokenizes corpus with jieba on load
- Returns scored results, deduplicates by first 80 chars of body text

### MCP Server (`mcp_server.py`)

Exposes tools via MCP protocol over stdio.

**Startup sequence:**
1. Load `config.yaml`
2. Auto-extract conversations (if `auto_extract: true`)
3. Load VectorStore + BM25Search
4. Initialize Tavily client (if API key configured)
5. Wait for MCP connections

**Tools:**
- `search_history` — hybrid/keyword/semantic search with session dedup
- `web_search` — Tavily API wrapper
- `clear_history` — reset dedup state

### Agent Loop (`agent.py`)

Standalone CLI mode with OpenAI-compatible tool calling.

- Auto-detects model from LM Studio
- Loop: user input → LLM → tool calls → LLM → response
- Max iterations guard (`max_iterations` config)

## Search Algorithm

### Reciprocal Rank Fusion (RRF)

Hybrid mode merges BM25 and semantic results using RRF:

```
RRF_score(d) = Σ weight_i / (k + rank_i(d))
```

Where:
- `k = 5` (constant, favors top-ranked documents)
- `weight_i` = `bm25_weight` or `vector_weight` (default 1:1)
- `rank_i(d)` = 0-based rank of document d in search i

**Process:**
1. Fetch `top_k * 3` results from each search engine
2. Merge into a unified document map (keyed by body text[:80])
3. Accumulate RRF scores from both engines
4. Filter: keep if BM25 score > 0 OR semantic cosine >= 0.5
5. Sort by RRF score descending

### Session Deduplication

Tracks returned chunks within a session using `_seen_keys` set:
- Key = first 80 chars of chunk body text
- Already-seen chunks are skipped
- `clear_history` tool resets the set for new topics

### Search Modes

| Mode | Behavior |
|---|---|
| `hybrid` | BM25 + semantic, RRF fusion (default, recommended) |
| `keyword` | BM25 only, good for exact term matching |
| `semantic` | Embedding cosine similarity only, good for conceptual queries |

## Data Flow

```
LM Studio conversations (~/.lmstudio/conversations/*.conversation.json)
    |
    v  extract_messages.py
knowledge/extracted_messages.txt
    |
    v  VectorStore.load()
Chunks + Embeddings (cached in .rag_cache/)
    |
    v  BM25Search.load()
Tokenized corpus (jieba)
    |
    v  search_history()
BM25 results + Semantic results
    |
    v  RRF fusion → Dedup → Return to LM Studio
```

## Caching

Embedding cache in `knowledge/.rag_cache/`:
- `meta.json` — file hash → chunk mapping
- `{hash}.npy` — numpy vector arrays
- Invalidation: MD5 hash of file content
- First load: embed all chunks. Subsequent loads: only re-embed changed files.

## Configuration Reference

All options in `config.yaml`:

| Option | Type | Default | Description |
|---|---|---|---|
| `api_base` | string | `http://127.0.0.1:1234/v1` | OpenAI-compatible API endpoint |
| `chat_model` | string | null (auto) | Chat model name |
| `embed_model` | string | `text-embedding-bge-small-zh-v1.5` | Embedding model |
| `knowledge_dir` | string | `knowledge` | Knowledge base directory |
| `chunk_size` | int | `500` | Max characters per chunk |
| `chunk_overlap` | int | `50` | Overlap between chunks |
| `include_assistant` | bool | `false` | Index AI responses |
| `top_k` | int | `3` | Default search results |
| `max_iterations` | int | `3` | Max tool call loops |
| `bm25_weight` | float | `1` | BM25 weight in RRF |
| `vector_weight` | float | `1` | Semantic weight in RRF |
| `auto_extract` | bool | `true` | Auto-extract on MCP startup |
| `tavily_api_key` | string | `""` | Tavily API key |
| `system_prompt` | string | null | Custom system prompt (agent mode) |

## Dependencies

| Package | Purpose |
|---|---|
| `openai` | API client for LLM and embeddings |
| `numpy` | Vector operations and cosine similarity |
| `pyyaml` | Configuration file parsing |
| `mcp` | MCP protocol server |
| `jieba` | Chinese text tokenization |
| `rank_bm25` | BM25Okapi implementation |
| `tavily-python` | Web search API (optional) |

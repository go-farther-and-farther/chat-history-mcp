# Local AI Agent

Local knowledge base search for [LM Studio](https://lmstudio.ai/) via MCP. Hybrid BM25 + semantic search with RRF fusion, session-level deduplication, and automatic conversation extraction.

## Features

- **MCP Server**: Integrates directly with LM Studio as a tool provider
- **Hybrid Search**: BM25 keyword + semantic embeddings, merged via Reciprocal Rank Fusion (RRF)
- **Session Dedup**: Tracks returned results across queries, avoids repetition
- **Multi-format**: Supports `.txt`, `.md`, and `.json` (Chatbox / LM Studio export)
- **Conversation Extraction**: Unified script to extract messages from LM Studio and Chatbox AI
- **Standalone Agent**: CLI mode with tool calling and configurable iteration limits

## Quick Start (MCP)

### Prerequisites

- Python 3.10+
- LM Studio with a chat model loaded

### Install

```bash
pip install -r requirements.txt
```

### Setup

1. Put your documents in `knowledge/` (supports `.txt`, `.md`, `.json`)

2. Copy config:
   ```bash
   cp config.example.yaml config.yaml
   ```

3. Add to `~/.lmstudio/mcp.json`:
   ```json
   {
     "mcpServers": {
       "local-knowledge-base": {
         "command": "python",
         "args": ["D:/path/to/local-ai-agent/mcp_server.py"]
       }
     }
   }
   ```

4. Restart LM Studio. The model now has access to `search_history` tool.

### MCP Tools

| Tool | Description |
|---|---|
| `search_history` | Search local knowledge base (hybrid BM25 + semantic, RRF fusion) |
| `web_search` | Search the web via Tavily API |
| `clear_history` | Clear search cache for new conversation topic |

## Extract Messages

Unified script to extract messages from LM Studio and Chatbox AI conversations:

```bash
python tools/extract_messages.py
```

Auto-scans both directories, outputs to `knowledge/extracted_messages.txt`. Configure at the top of the script:

| Parameter | Default | Description |
|---|---|---|
| `INCLUDE_ASSISTANT` | `True` | Extract AI responses too |
| `MAX_LEN` | `500` | Max characters per message |
| `MAX_MSGS` | `0` | Max messages per session (0 = unlimited) |

## Standalone Agent

Run the agent directly in CLI:

```bash
python agent.py
```

### CLI Options

```bash
python agent.py                           # defaults
python agent.py --dir ./my_docs           # custom knowledge directory
python agent.py --model qwen3-7b          # specify model
python agent.py --config my_config.yaml   # custom config file
python agent.py --api-base http://host:port/v1  # remote API
python agent.py --include-assistant       # index AI responses too
```

### Chat Commands

| Command | Description |
|---|---|
| `/rag <dir>` | Load knowledge base from directory |
| `/clear` | Clear conversation history |
| `/model` | Re-detect available model |
| `/quit` | Exit |

## Configuration

Edit `config.yaml`:

| Option | Default | Description |
|---|---|---|
| `api_base` | `http://127.0.0.1:1234/v1` | OpenAI-compatible API endpoint |
| `chat_model` | auto-detect | Chat model name |
| `embed_model` | `text-embedding-bge-small-zh-v1.5` | Embedding model |
| `knowledge_dir` | `knowledge` | Path to knowledge base |
| `chunk_size` | `500` | Max characters per chunk |
| `chunk_overlap` | `50` | Overlap between chunks |
| `include_assistant` | `false` | Index AI responses alongside user input |
| `top_k` | `3` | Default search results |
| `max_iterations` | `3` | Max tool call loops per query |

## How It Works

1. **Load**: Documents are split by `=== topic ===` headers, then chunked with overlap
2. **Embed**: Each chunk is embedded via the embedding model and normalized
3. **Search**: BM25 keyword + semantic search run in parallel, results merged via RRF
4. **Dedup**: Previously returned chunks are filtered out within the session

```
User Query
    |
    v
search_history (MCP tool / agent tool call)
    |
    +-- BM25 Keyword Search (jieba tokenization, Chinese n-grams)
    +-- Semantic Search (cosine similarity on embeddings)
    |
    v
Reciprocal Rank Fusion (RRF, k=5)
    |
    v
Dedup (filter already-seen chunks)
    |
    v
Results returned to LM Studio / Agent
```

## License

MIT

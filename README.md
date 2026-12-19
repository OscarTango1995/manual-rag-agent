# Manual RAG Agent

A simple PDF-ingesting RAG chatbot — drop manuals/handbooks/docs in as PDFs, ask questions, get answers grounded in that content.

- **Orchestration**: LangChain
- **Vector DB**: Pinecone
- **Embeddings**: local `sentence-transformers` model (no extra API key required)
- **LLM**: pluggable — choose one via `.env`:
  - **Anthropic Claude** (default)
  - **OpenAI**
  - **Ollama** — fully local, no API key, no cost

## 1. Set up credentials

```bash
cp .env.example .env
```

Fill in `.env`:

- `LLM_PROVIDER` — `anthropic` (default), `openai`, or `ollama`
- `PINECONE_API_KEY` — from https://app.pinecone.io
- `PINECONE_INDEX_NAME` — any name you like; it's created automatically if it doesn't exist

Then, depending on `LLM_PROVIDER`:

- **anthropic**: set `ANTHROPIC_API_KEY` (from https://console.anthropic.com/settings/keys) and optionally `CLAUDE_MODEL` (defaults to `claude-opus-5`; swap to `claude-sonnet-5` or `claude-haiku-4-5` for cheaper/faster)
- **openai**: set `OPENAI_API_KEY` (from https://platform.openai.com/api-keys) and optionally `OPENAI_MODEL` (defaults to `gpt-4o-mini`)
- **ollama**: no key needed — set `OLLAMA_MODEL` if you want something other than the default `llama3.2`

## 2. Build the image

```bash
docker compose build
```

## 3. Add your manuals

Drop PDF files into the `manuals/` directory:

```bash
cp ~/Downloads/employee-handbook.pdf manuals/
```

## 4. Ingest them into Pinecone

```bash
docker compose run --rm app python ingest.py
```

Re-run this any time you add, remove, or change PDFs in `manuals/`.

## 5. Chat

```bash
docker compose run --rm app python chat.py
```

(or just `docker compose up`, since `chat.py` is the default command)

Ask questions about your manuals; type `exit` to quit.

### Running fully locally with Ollama (no API key, no cost)

If you don't have (or don't want to spend) Anthropic/OpenAI credits, set `LLM_PROVIDER=ollama` in `.env` and run the LLM in its own container — everything, including embeddings, then runs locally:

```bash
docker compose up -d ollama
docker compose exec ollama ollama pull llama3.2
docker compose run --rm app python chat.py
```

- `llama3.2` (3B) is a reasonable default for CPU-only machines — small enough to run without a GPU, though slower and less capable than Claude/GPT-4o-mini.
- If you have a GPU available to Docker, try a bigger model (e.g. `llama3.1:8b`, `qwen2.5:7b`) by changing `OLLAMA_MODEL` in `.env`.
- The first `ollama pull` downloads the model weights (several GB) and can take a few minutes.

## How it works

- `ingest.py` — loads every PDF in `manuals/`, splits it into ~1000-character chunks, embeds each chunk locally, and upserts into your Pinecone index (creating the index on first run).
- `chat.py` — on each question, retrieves the top 4 most relevant chunks from Pinecone and asks the configured LLM to answer using only that context, streaming the response back to the terminal.
- `config.py` — loads settings from `.env` and picks the LLM provider based on `LLM_PROVIDER`.

## Notes

- The first `ingest.py`/`chat.py` run downloads the embedding model (~80MB); it's cached in a Docker volume (`hf-cache`) so later runs are fast.
- To swap embedding providers (e.g. Voyage AI, which Anthropic recommends) or the chunking strategy, edit `EMBEDDING_MODEL` in `.env` and the splitter settings in `ingest.py`.
- The pipeline is text-only — it extracts the text layer from PDFs but does not read images/diagrams or OCR scanned pages.
- This is deliberately minimal — no chat history/memory, no citations UI, no web frontend. Feel free to fork and extend.

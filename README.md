# ⚡ K-Electric AI Call Center

A real-time AI call center for K-Electric built with **OpenAI Realtime API**, **Pinecone**, and **FastAPI** — using **WebSockets only**.

---

## 🏗️ Architecture

```
Browser (HTML + WebAudio)
        │  WebSocket (/ws/call)
        ▼
FastAPI (main.py)
        │  WebSocket Proxy
        ▼
OpenAI Realtime API (GPT-4o)
        │  Function Call: search_ke_knowledge
        ▼
FastAPI Tool Handler
        │
        ▼
Pinecone Vector DB  ◄──── Scraped KE Data (ingest.py)
```

---

## 📁 Project Structure

```
ke-callcenter/
├── main.py           # FastAPI app + WebSocket proxy + tool handler
├── scraper.py        # K-Electric website scraper
├── vector_store.py   # Pinecone ingestion & query functions
├── ingest.py         # One-time data ingestion pipeline
├── requirements.txt  # Python dependencies
├── .env.example      # Environment variables template
├── templates/
│   └── index.html    # Browser UI (HTML + WebAudio API)
└── static/           # Static assets
```

---

## 🚀 Setup & Installation

### 1. Clone and install dependencies

```bash
cd ke-callcenter
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Edit .env and fill in your API keys:
# - OPENAI_API_KEY
# - PINECONE_API_KEY
# - PINECONE_INDEX_NAME (default: ke-callcenter)
```

### 3. Run the data ingestion pipeline (one-time)

```bash
python ingest.py
```

This will:
1. Scrape key pages from `https://www.ke.com.pk`
2. Generate embeddings using `text-embedding-3-small`
3. Upsert vectors into your Pinecone index

### 4. Start the FastAPI server

```bash
uvicorn main:app --reload --port 8000
```

### 5. Open the call center UI

Visit: **http://localhost:8000**

Click **Start Call** to begin talking to Zara, the K-Electric AI agent.

---

## 🔑 Required API Keys

| Key | Where to get |
|-----|-------------|
| `OPENAI_API_KEY` | [platform.openai.com](https://platform.openai.com) — needs Realtime API access |
| `PINECONE_API_KEY` | [app.pinecone.io](https://app.pinecone.io) — free tier works |

---

## 🎙️ How It Works

### WebSocket Flow

```
1. Browser connects to ws://localhost:8000/ws/call
2. FastAPI opens a second WebSocket to OpenAI Realtime API
3. Browser sends raw PCM16 audio chunks over WebSocket
4. FastAPI forwards audio to OpenAI
5. OpenAI streams back:
   - Audio response (PCM16 chunks)
   - Text transcripts
   - Function call events
6. When OpenAI calls search_ke_knowledge():
   - FastAPI queries Pinecone (top_k=3)
   - Returns results as function output
   - OpenAI continues conversation with retrieved context
```

### Voice Activity Detection
- Server-side VAD (OpenAI handles turn detection)
- 700ms silence threshold for natural conversation flow

### Pinecone Query (top_k=3)
```python
results = query_knowledge_base(query, top_k=3)
# Returns top 3 most semantically similar chunks
# Each result: { score, text, url, title, type }
```

---

## 🤖 Agent Configuration

- **Voice**: Shimmer (warm, professional)
- **Model**: GPT-4o Realtime Preview
- **System prompt**: Zara, K-Electric customer service rep
- **Languages**: English + Urdu code-switching
- **Tool**: `search_ke_knowledge` → Pinecone

---

## 🌐 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Call center UI |
| `/ws/call` | WebSocket | Real-time call proxy |
| `/health` | GET | Health check |
| `/api/kb-stats` | GET | Pinecone index statistics |
| `/api/search` | POST | Direct KB search (testing) |

---

## 💡 Extending the Knowledge Base

To add more data to Pinecone, edit `scraper.py`:
- Add URLs to `TARGET_PATHS`
- Add entries to `get_static_knowledge()`
- Re-run `python ingest.py`

---

## ⚠️ Important Notes

1. **OpenAI Realtime API** requires a paid OpenAI account with Realtime API access
2. **Pinecone free tier** supports 1 index with up to 100K vectors (more than enough)
3. Run `ingest.py` before starting the server for the first time
4. The browser needs **microphone permission** to function
5. Audio is PCM16 at 24kHz (required by OpenAI Realtime API)

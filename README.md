# Pulmo-AI — Domain-Specialized Medical RAG Chatbot

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0.3-000000?logo=flask&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3.26-1C3C3C)
![Pinecone](https://img.shields.io/badge/Pinecone-Serverless-000000)
![FastEmbed](https://img.shields.io/badge/FastEmbed-ONNX_~67MB-0ea5e9)
![Render](https://img.shields.io/badge/Deploy-Render_Ready-46E3B7?logo=render&logoColor=white)
[![Live Demo](https://img.shields.io/badge/Live_Demo-Pulmo--AI-0ea5e9?logo=render&logoColor=white)](https://medical-chatbot-0j1m.onrender.com/)

> **Live App:** [https://medical-chatbot-0j1m.onrender.com/](https://medical-chatbot-0j1m.onrender.com/) *(Render free-tier instances may take ~30–50s to wake on the first request after inactivity.)*

**Pulmo-AI** is a production-ready **Retrieval-Augmented Generation (RAG)** medical knowledge assistant built with **Flask**, **LangChain**, **FastEmbed (`BAAI/bge-small-en-v1.5`)**, **Pinecone Serverless**, and **OpenRouter**. Designed to run comfortably within a **512 MB RAM** cloud tier (via lightweight ONNX embeddings instead of PyTorch), it delivers grounded, cited answers across clinical, diagnostic, CT/pulmonary, and general medical literature queries.

---

## Architecture

```mermaid
flowchart LR
    U["User Query + Chat History"] --> F["Flask API (/ask)"]
    F --> E["FastEmbed (BAAI/bge-small-en-v1.5, 384-d)"]
    E --> P["Pinecone Serverless (3,578 vectors, k=10)"]
    P --> R["Hybrid Reranker (Cosine + Lexical Overlap - Noise Filter, top-3)"]
    R --> T["Context-Grounded Prompt (1,000-char chunks + history)"]
    T --> L["OpenRouter LLM (Nemotron 3.5 Lightning)"]
    L --> UI["Responsive Web UI (Markdown + Dark/Light Theme)"]
```

---

## RAGAS Evaluation & Engineering Improvements

Evaluated end-to-end across **30 diverse medical queries** grounded in the 637-page reference textbook (`data/Medical_book.pdf` → `3,578` Pinecone vectors) using **RAGAS 0.4.3** (`openai/gpt-oss-120b` generator, `openai/gpt-oss-20b` judge):

| Metric | Baseline (`30/30`) | Improved (`30/30`) | Absolute Gain | Relative Gain |
|---|---:|---:|---:|---:|
| **Faithfulness** | `0.6234` | **`0.8025`** | **`+0.1791`** | **`+28.7%`** |
| **Answer Relevancy** | `0.9232` | **`0.9249`** | `+0.0017` | `+0.2%` |
| **Context Precision** | `0.8389` | **`0.9417`** | **`+0.1028`** | **`+12.3%`** |

### Key Optimizations Applied in [`src/helper.py`](src/helper.py)
1. **Hybrid Vector + Lexical Reranker (`retrieve_with_rerank`):** Replaced MMR (`k=3, fetch_k=6`), which previously pushed relevant consecutive textbook chunks out on multi-part queries, with dense cosine search (`fetch_k=10`) reranked by query-term overlap and bibliography/organization directory noise filtering (`k=3`).
2. **Full Chunk Retention (`MAX_CHARS_PER_CHUNK: 600 → 1000`):** Eliminated mid-paragraph truncation so the generator receives full `1,000`-character indexed passages (`200`-char overlap).
3. **Strict Context-Grounded Prompting (`MEDICAL_PROMPT_TEMPLATE`):** Constrained medical answers to synthesize strictly from retrieved literature rather than injecting unsupported parametric claims.
4. **Reasoning Token Budget & Resilience Fixes:**
   - Switched OpenRouter payload to `extra_body={"reasoning": {"enabled": False}}` with `max_tokens=1024` and `request_timeout=45` so reasoning models do not exhaust the token budget on hidden thinking tokens.
   - Added retry protection in `retrieve_with_rerank` against transient Pinecone connection resets (`RemoteDisconnected` / `ProtocolError`).

---

## Key Features
- **Hybrid Retrieval Pipeline:** Combines 384-dimensional `BAAI/bge-small-en-v1.5` cosine similarity with pure-Python lexical reranking and reference-section noise suppression (`<5ms` overhead, zero extra API calls).
- **Lightweight Memory Footprint:** Uses `fastembed` (ONNX runtime, ~67 MB model) so the app runs reliably on Render's Free Tier (`512 MB` RAM).
- **Multi-Turn Conversation Context:** Tracks recent conversation history in `/ask` to resolve follow-up questions accurately.
- **Modern Responsive Chat UI:** Includes persistent local chat history, search filtering, suggested clinical prompts, Markdown/code highlighting (`marked.js` + `highlight.js`), and Dark/Light theme switching.

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Backend** | Flask `3.0.3`, Gunicorn `22.0.0`, Python `3.11` |
| **Orchestration** | LangChain `0.3.26` (`RunnableLambda`, `PromptTemplate`) |
| **Embeddings** | FastEmbed `0.4.2` (`BAAI/bge-small-en-v1.5`, 384 dimensions) |
| **Vector Store** | Pinecone Serverless (`cosine`, AWS `us-east-1`, `3,578` chunks) |
| **LLM Gateway** | OpenRouter (`nvidia/nemotron-3.5-lightning:free`, configurable via `OPENROUTER_MODEL`) |
| **Frontend** | HTML5, CSS3 (`modern_ui.css`), Vanilla JS (`app_logic.js`), Marked.js, Highlight.js |
| **Deployment** | Render Blueprint (`render.yaml`, `Procfile`, `runtime.txt`) |

---

## Quick Start (Local Development)

### Prerequisites
- Python `3.11+`
- [Pinecone](https://www.pinecone.io/) API Key
- [OpenRouter](https://openrouter.ai/) API Key

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Satyam999999/Pulmo-AI.git
   cd Pulmo-AI
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # macOS/Linux:
   source venv/bin/activate
   # Windows:
   venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your keys:
   ```env
   PINECONE_API_KEY=your_pinecone_api_key_here
   OPENROUTER_API_KEY=your_openrouter_api_key_here
   # Optional: override default OpenRouter model
   # OPENROUTER_MODEL=nvidia/nemotron-3.5-lightning:free
   SECRET_KEY=your_flask_secret_key_here
   PORT=5000
   ```

5. **Index the medical knowledge base (first run only):**
   ```bash
   python store_index.py
   ```

6. **Run the Flask application:**
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your browser.

---

## Cloud Deployment (Render)

**Live Deployment:** [https://medical-chatbot-0j1m.onrender.com/](https://medical-chatbot-0j1m.onrender.com/)

This repository includes a pre-configured [`render.yaml`](render.yaml) Blueprint and [`Procfile`](Procfile):

1. Go to [dashboard.render.com](https://dashboard.render.com/) → **New +** → **Blueprint**.
2. Connect **`Satyam999999/Pulmo-AI`**.
3. Provide **`PINECONE_API_KEY`** and **`OPENROUTER_API_KEY`** when prompted (`SECRET_KEY` is auto-generated).
4. Click **Apply** to build and launch (`gunicorn app:app --timeout 120 --workers 1`).

---

## Project Structure
```text
Pulmo-AI/
├── app.py                  # Flask server, routes (/ and /ask), history formatting
├── store_index.py          # PDF ingestion, RecursiveCharacterTextSplitter, Pinecone upsert
├── src/
│   └── helper.py           # FastEmbed loader, Pinecone setup, hybrid reranker, RAG chain
├── templates/
│   └── index.html          # Responsive chat interface with sidebar & theme toggle
├── static/
│   ├── app_logic.js        # Client-side state, /ask fetch, Markdown rendering
│   ├── modern_ui.css       # Light/Dark theme UI styles
│   └── style.css           # Base styling and animations
├── data/
│   └── Medical_book.pdf    # Reference medical encyclopedia (637 pages)
├── render.yaml             # Render deployment blueprint
├── Procfile                # Gunicorn WSGI entry point
├── requirements.txt        # Pinned Python dependencies
├── runtime.txt             # Python 3.11.0 runtime spec
└── .env.example            # Environment variable template
```

---

## Medical Disclaimer
Pulmo-AI provides information synthesized from medical literature for educational and informational purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment.

## License
MIT License

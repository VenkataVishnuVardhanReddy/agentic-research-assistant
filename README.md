# Agentic Research Assistant

A production-grade, multi-agent RAG (Retrieval-Augmented Generation) research assistant built with **LangChain**, **LangGraph**, and **Groq (Llama 3.1)**.

## Features

- 🔀 **Intelligent Routing** — Automatically routes questions to **Arxiv** (academic papers) or **Wikipedia** (general knowledge) based on the query
- 🔍 **Query Rewriting** — Optimizes the user's question into the best possible search query for each data source
- 📄 **Document Retrieval** — Fetches and ranks top relevant documents from the chosen source
- ✅ **Hallucination Grading** — Verifies the LLM's answer is grounded in retrieved documents, with up to 3 automatic retries
- 🌐 **Streamlit Dashboard** — A clean web UI to submit questions and view answers + sources
- 🔗 **FastAPI Webhook** — A `/api/research` endpoint for integration with **n8n** automation workflows

## Architecture

```
User Question
     │
     ▼
[Route Question] ──► Wikipedia or Arxiv?
     │
     ▼
[Rewrite Query] ──► Optimize for search API
     │
     ▼
[Retrieve Docs] ──► Fetch top-k documents
     │
     ▼
[Grade Docs] ──► Filter irrelevant documents
     │
     ▼
[Generate Answer] ──► LLM answers from context
     │
     ▼
[Check Hallucination] ──► Grounded? Yes → Done | No → Retry (max 3x)
```

## Setup

### 1. Clone the repository
```bash
git clone https://github.com/VenkataVishnuVardhanReddy/agentic-research-assistant.git
cd agentic-research-assistant
```

### 2. Create a virtual environment and install dependencies
```bash
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate # macOS/Linux

pip install -r requirements.txt
```

### 3. Configure environment variables
Create a `.env` file in the root directory:
```
GROQ_API_KEY=your_groq_api_key_here
```
Get your free API key at [console.groq.com](https://console.groq.com).

## Running

### Streamlit Dashboard (recommended)
```bash
streamlit run dashboard.py
```
Then open [http://localhost:8501](http://localhost:8501) in your browser.

### FastAPI Server (for n8n webhooks)
```bash
python server.py
```
Then POST to `http://localhost:8000/api/research`:
```json
{ "question": "What are the latest advancements in RAG for LLMs?" }
```

### Quick CLI Test
```bash
python test_agent.py
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| LLM | Groq — Llama 3.1 8B Instant |
| Agent Orchestration | LangGraph |
| Retrieval | LangChain (Arxiv + Wikipedia) |
| Web UI | Streamlit |
| API Server | FastAPI + Uvicorn |
| Environment | Python 3.11+ |

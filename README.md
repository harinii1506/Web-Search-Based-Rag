# Web-Enhanced RAG Intelligence System

An intelligent research assistant built with **Python**, **Streamlit**, **Groq API**, **Tavily**, **Playwright**, **Sentence Transformers**, and **FAISS**.

## Features

- **Document RAG**: Upload PDFs (with Tesseract OCR fallback for scanned documents), chunk with paragraph/sentence awareness, embed locally using `all-MiniLM-L6-v2`, and retrieve top-K chunks from persistent FAISS storage with filename and page citations.
- **Live Web Search**: Intelligent routing to Tavily Search for current topics.
- **Real Website Extraction**: SSRF-protected HTTP extraction via `requests` + `BeautifulSoup`, with headless Playwright Chromium fallback for JavaScript-rendered pages.
- **Hybrid RAG**: Combines uploaded PDF context and live web search with separate source citations.
- **Visual Grounding**: Automatically retrieves and validates one relevant attributed image per query.
- **Groq LLM Inference**: Real-time streaming and non-streaming chat completions powered by the official `groq` Python SDK (`llama-3.3-70b-versatile` default).

## Installation (Windows PowerShell)

```powershell
pip install -r requirements.txt
playwright install chromium
```

## Configuration

Copy `.env.example` to `.env` and add your API keys:

```env
TAVILY_API_KEY=your_tavily_api_key_here
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_TEMPERATURE=0.2
GROQ_MAX_TOKENS=2048
GROQ_TIMEOUT=60
GROQ_MAX_RETRIES=2
```

> **Note:** Relevant prompts and retrieved PDF/web context are sent to the external Groq API for response generation. Embeddings remain 100% local via Sentence Transformers and FAISS.

## Running the Application

```powershell
python -m streamlit run app.py
```

## Running Tests

```powershell
python -m pytest -v
```

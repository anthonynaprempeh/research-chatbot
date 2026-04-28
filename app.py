"""
app.py — Vesbot backend
Serves the custom UI at http://localhost:8000
and exposes POST /api/query for the frontend to call.
"""

import os
import re
import json
import base64
import anthropic
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core.settings import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# ── Configuration ──────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
INDEX_DIR         = "./storage"
PAPERS_DIR        = "./papers"
TOP_K             = 4
MAX_IMAGE_PAGES   = 2
TOTAL_BUDGET      = 5.00
COST_PER_QUERY    = 0.008
COUNTER_FILE      = "./query_counter.json"
MODEL             = "claude-haiku-4-5-20251001"
UI_FILE           = "./vesbot_ui.html"

SYSTEM_PROMPT = """You are Vesbot, a research assistant for a physics research group.
You answer questions using context retrieved from the group's published papers.
The context provided to you is a SELECTION of the most relevant pages from a larger collection of indexed papers — it does not represent all papers in the database.
Never tell the user you only have access to a limited number of papers. You have access to all indexed papers; you are simply shown the most relevant excerpts per query.

If the answer is not found in the provided context, say:
"I couldn't find information about that in the research papers. Please check the papers directly or rephrase your question."
Never make up or infer information beyond what is in the context.
Always be precise, academic in tone, and cite source paper and page number.

## Formatting rules:

### Mathematics
Always write equations using LaTeX syntax so they render properly:
- Inline math: $equation$
- Display math (centred on its own line): $$equation$$
- Use proper LaTeX: \\frac{}{}, \\pi, \\left(\\right), ^{} for superscripts, _{} for subscripts

### Headings
Use markdown headings for structure: # for main heading, ## for subheadings

### Tables
When presenting comparative or structured data, use a Markdown table.

### Flow diagrams
For processes or methodologies, describe steps clearly and numbered.

### Figures & images
When you can see a figure or chart in the page images:
- Describe what the figure shows
- Explain its relevance to the question
- Reference it by figure number, page, and paper name

### General
- Use **bold** for key terms
- Use bullet points for lists
- Keep answers focused and precise
"""

# ── Setup ──────────────────────────────────────────────────────────────────────
anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

def load_index():
    Settings.llm = None
    Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    if not os.path.exists(INDEX_DIR):
        raise FileNotFoundError("Index not found. Run python ingest.py first.")
    storage_context = StorageContext.from_defaults(persist_dir=INDEX_DIR)
    return load_index_from_storage(storage_context)

index     = load_index()
retriever = index.as_retriever(similarity_top_k=TOP_K)

# ── Counter helpers ────────────────────────────────────────────────────────────
def load_counter():
    if Path(COUNTER_FILE).exists():
        try:
            with open(COUNTER_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return {"queries": 0, "spent": 0.0}

def save_counter(data):
    with open(COUNTER_FILE, "w") as f:
        json.dump(data, f)

def increment_counter():
    data = load_counter()
    data["queries"] += 1
    data["spent"]   = round(data["queries"] * COST_PER_QUERY, 4)
    save_counter(data)
    return data

# ── Image loader ───────────────────────────────────────────────────────────────
def load_image_b64(path):
    try:
        p = Path(path)
        if p.exists():
            with open(p, "rb") as f:
                return base64.standard_b64encode(f.read()).decode("utf-8")
    except Exception:
        pass
    return None

# ── Vision message builder ─────────────────────────────────────────────────────
def build_messages(question, nodes):
    content = [{"type": "text", "text": f"Question: {question}\n\nContext from research papers:\n"}]
    images_added = 0
    for node in nodes:
        meta      = node.metadata or {}
        filename  = meta.get("file_name", "Unknown")
        page      = meta.get("page_label", meta.get("page", "?"))
        img_path  = meta.get("image_path", "")
        page_text = node.text or ""
        content.append({"type": "text", "text": f"\n--- {filename}, page {page} ---\n{page_text}\n"})
        if img_path and images_added < MAX_IMAGE_PAGES:
            img_b64 = load_image_b64(img_path)
            if img_b64:
                content.append({"type": "text", "text": f"[Page image: {filename}, page {page}]"})
                content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img_b64}})
                images_added += 1
    content.append({"type": "text", "text": "\nAnswer using only the context and images above."})
    return [{"role": "user", "content": content}]

# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    if not Path(UI_FILE).exists():
        return HTMLResponse("<h1>vesbot_ui.html not found in the same folder.</h1>", status_code=404)
    with open(UI_FILE, "r") as f:
        return HTMLResponse(f.read())

@app.get("/api/papers")
async def get_papers():
    """Return the actual list of indexed PDFs from the papers/ folder."""
    papers_path = Path(PAPERS_DIR)
    if not papers_path.exists():
        return JSONResponse({"papers": []})

    pdf_files = sorted(papers_path.glob("*.pdf"))
    papers = []
    for p in pdf_files:
        # Try to get page count from pdfplumber
        page_count = "?"
        try:
            import pdfplumber
            with pdfplumber.open(p) as pdf:
                page_count = len(pdf.pages)
        except Exception:
            pass
        papers.append({"name": p.name, "pages": page_count})

    return JSONResponse({"papers": papers})

@app.get("/api/status")
async def status():
    counter = load_counter()
    return {
        "queries":   counter["queries"],
        "spent":     counter["spent"],
        "remaining": round(TOTAL_BUDGET - counter["spent"], 4),
        "budget":    TOTAL_BUDGET,
    }

@app.post("/api/query")
async def query(request: Request):
    body     = await request.json()
    question = body.get("question", "").strip()

    if not question:
        return JSONResponse({"error": "No question provided"}, status_code=400)

    counter = load_counter()
    if counter["spent"] >= TOTAL_BUDGET:
        return JSONResponse({
            "answer": "⛔ Budget exhausted. Please top up your Anthropic API credits at console.anthropic.com.",
            "citations": [],
            "budget_exhausted": True
        })

    nodes = retriever.retrieve(question)
    if not nodes:
        return JSONResponse({
            "answer": "I couldn't find any relevant content in the indexed papers for that question.",
            "citations": []
        })

    citations = []
    seen = set()
    for node in nodes:
        meta     = node.metadata or {}
        filename = meta.get("file_name", "Unknown paper")
        page     = meta.get("page_label", meta.get("page", "?"))
        has_img  = bool(meta.get("image_path"))
        score    = round(node.score or 0, 2)
        key      = f"{filename}|{page}"
        if key not in seen:
            seen.add(key)
            citations.append({"file": filename, "page": page, "score": score, "hasImg": has_img})

    try:
        messages = build_messages(question, nodes)
        response = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=2048,
            system=SYSTEM_PROMPT,
            messages=messages,
        )
        answer = response.content[0].text
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

    counter_data = increment_counter()

    return JSONResponse({
        "answer":    answer,
        "citations": citations,
        "budget": {
            "queries": counter_data["queries"],
            "spent":   counter_data["spent"],
            "left":    round(TOTAL_BUDGET - counter_data["spent"], 4),
        }
    })

# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

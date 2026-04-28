"""
ingest.py — Vision-enabled PDF ingestion.

This version extracts BOTH text and page images from your PDFs so the
chatbot can see figures, charts, diagrams, and plots.

Run this once (or whenever you add new papers):
    python ingest.py

Requirements (install via Homebrew on Mac):
    brew install poppler

Put all your PDFs in the ./papers folder before running.
"""

import os
import sys
import json
import base64
import subprocess
import shutil
from pathlib import Path

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.core.settings import Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import pdfplumber

# ── Configuration ──────────────────────────────────────────────────────────────
PAPERS_DIR   = "./papers"       # Put your PDFs here
INDEX_DIR    = "./storage"      # Vector index saved here
IMAGES_DIR   = "./page_images"  # Page images saved here
CHUNK_SIZE   = 512
CHUNK_OVERLAP = 64
IMAGE_DPI    = 150              # Higher = better quality but larger files

# ── Setup embedding model ──────────────────────────────────────────────────────
print("🔧 Setting up embedding model (downloads once, ~130 MB)...")
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
Settings.llm = None

# ── Check poppler (needed for pdftoppm) ───────────────────────────────────────
if not shutil.which("pdftoppm"):
    print("\n⚠️  poppler not found. Install it with:")
    print("   brew install poppler")
    print("\nThen run this script again.")
    sys.exit(1)

# ── Check papers folder ────────────────────────────────────────────────────────
papers_path = Path(PAPERS_DIR)
if not papers_path.exists():
    papers_path.mkdir()
    print(f"\n📁 Created '{PAPERS_DIR}/' — add your PDFs there and run again.")
    sys.exit(0)

pdf_files = sorted(papers_path.glob("*.pdf"))
if not pdf_files:
    print(f"\n⚠️  No PDFs found in '{PAPERS_DIR}/'.")
    sys.exit(0)

print(f"\n📚 Found {len(pdf_files)} PDF(s):")
for f in pdf_files:
    print(f"   • {f.name}")

# ── Prepare output directories ─────────────────────────────────────────────────
Path(IMAGES_DIR).mkdir(exist_ok=True)
Path(INDEX_DIR).mkdir(exist_ok=True)

# ── Process each PDF ───────────────────────────────────────────────────────────
all_nodes = []
splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

for pdf_path in pdf_files:
    pdf_name = pdf_path.stem           # filename without extension
    pdf_label = pdf_path.name          # full filename e.g. smith-2023.pdf
    images_subdir = Path(IMAGES_DIR) / pdf_name
    images_subdir.mkdir(exist_ok=True)

    print(f"\n📄 Processing: {pdf_label}")

    # ── Step 1: Rasterize all pages to images ──────────────────────────────────
    print(f"   🖼️  Rasterizing pages at {IMAGE_DPI} DPI...")
    prefix = str(images_subdir / "page")
    result = subprocess.run(
        ["pdftoppm", "-jpeg", "-r", str(IMAGE_DPI), str(pdf_path), prefix],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        print(f"   ⚠️  pdftoppm error: {result.stderr.strip()}")
        continue

    # Collect generated image paths in page order
    image_files = sorted(images_subdir.glob("page-*.jpg"))
    if not image_files:
        image_files = sorted(images_subdir.glob("page*.jpg"))
    print(f"   ✓  {len(image_files)} page image(s) saved")

    # ── Step 2: Extract text per page ─────────────────────────────────────────
    print(f"   📖 Extracting text...")
    try:
        with pdfplumber.open(pdf_path) as pdf:
            pages_text = []
            for page in pdf.pages:
                text = page.extract_text() or ""
                pages_text.append(text.strip())
    except Exception as e:
        print(f"   ⚠️  Text extraction error: {e}")
        pages_text = [""] * len(image_files)

    print(f"   ✓  {len(pages_text)} page(s) of text extracted")

    # ── Step 3: Build nodes (one per page, with image path in metadata) ────────
    for page_idx, page_text in enumerate(pages_text):
        page_num = page_idx + 1

        # Match image file for this page (pdftoppm zero-pads based on total pages)
        matching_images = [
            f for f in image_files
            if f.stem.endswith(str(page_num).zfill(len(str(len(pages_text)))))
            or f.stem == f"page-{str(page_num).zfill(len(str(len(pages_text))))}"
        ]
        img_path = str(matching_images[0]) if matching_images else ""

        if not page_text and not img_path:
            continue  # skip empty pages with no image

        # ── Smart abstract tagging ─────────────────────────────────────────────
        # Scan the actual text to detect whether this page contains the abstract,
        # rather than assuming it's always page 1. We check pages 1-3 for the
        # word "abstract" (case-insensitive). If found, we prepend a retrieval
        # hint so abstract queries correctly surface this page.
        is_abstract_page = (
            page_num <= 3
            and page_text
            and "abstract" in page_text.lower()
        )
        if is_abstract_page:
            retrieval_text = (
                f"[ABSTRACT — {pdf_label}, page {page_num}]\n"
                f"Abstract: {page_text}"
            )
        else:
            retrieval_text = page_text if page_text else f"[Page {page_num} of {pdf_label} — visual content only]"

        node = TextNode(
            text=retrieval_text,
            metadata={
                "file_name":    pdf_label,
                "page":         page_num,
                "page_label":   str(page_num),
                "image_path":   img_path,
                "is_abstract":  is_abstract_page,
            },
            excluded_embed_metadata_keys=["image_path", "is_abstract"],
            excluded_llm_metadata_keys=["image_path", "is_abstract"],
        )
        all_nodes.append(node)

    print(f"   ✓  {len(pages_text)} node(s) created for {pdf_label}")

# ── Step 4: Embed and index ────────────────────────────────────────────────────
if not all_nodes:
    print("\n⚠️  No content found across all PDFs. Check your files.")
    sys.exit(1)

print(f"\n🔢 Building vector index from {len(all_nodes)} page nodes...")
index = VectorStoreIndex(all_nodes, show_progress=True)

print(f"\n💾 Saving index to '{INDEX_DIR}/'...")
index.storage_context.persist(persist_dir=INDEX_DIR)

print("\n✅ Done! Vision-enabled index is ready.")
print("   → Now run: chainlit run app.py")
print(f"\n   Papers indexed: {[f.name for f in pdf_files]}")
print(f"   Page images saved to: {IMAGES_DIR}/")

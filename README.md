# 🔬 Research Paper Chatbot (Vision-Enabled)

A private AI chatbot that answers questions from your research group's papers —
with citations, tables, flow diagrams, and the ability to **see and interpret
figures, charts, and images** in your PDFs.

---

## 📁 Project Structure

```
research-chatbot/
├── app.py            ← the chat app
├── ingest.py         ← indexes your PDFs (run once)
├── requirements.txt  ← Python dependencies
├── papers/           ← PUT YOUR PDFs HERE
├── storage/          ← auto-created vector index
└── page_images/      ← auto-created page image cache
```

---

## 🚀 Setup (Mac — do this once)

### Step 1 — Install Python 3.10+
```bash
python3 --version
```
If not installed: https://www.python.org/downloads/

### Step 2 — Install poppler (needed for PDF → image conversion)
```bash
brew install poppler
```
If you don't have Homebrew: https://brew.sh

### Step 3 — Open Terminal and navigate to this folder
```bash
cd path/to/research-chatbot
```

### Step 4 — Create a virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
```
> You'll see `(venv)` in your terminal. Run this every time you open a new terminal.

### Step 5 — Install Python dependencies
```bash
pip install -r requirements.txt
```
> Takes 3–5 minutes the first time.

### Step 6 — Set your Anthropic API key
Get your key at: https://console.anthropic.com/keys
```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```
> To make this permanent, add the line to your `~/.zshrc`:
> `echo 'export ANTHROPIC_API_KEY="sk-ant-..."' >> ~/.zshrc`

### Step 7 — Add your papers
Copy all your PDF files into the `papers/` folder.

### Step 8 — Index your papers (run once)
```bash
python ingest.py
```
This will:
- Convert every page of every PDF to a JPEG image
- Extract text from every page
- Build a searchable vector index
- Save everything to `storage/` and `page_images/`

> ⏱️ Expect ~1–2 minutes per paper depending on page count.

### Step 9 — Start the chatbot
```bash
chainlit run app.py
```
Your browser opens at http://localhost:8000 🎉

---

## 💬 What it can do

| Capability | Example question |
|---|---|
| Answer with citations | "What was the main finding of the 2022 study?" |
| Describe figures | "What does Figure 3 show in smith-2023.pdf?" |
| Interpret charts | "What trend is shown in the results graph?" |
| Build tables | "Compare the methods used across all three papers" |
| Draw flow diagrams | "Show me the methodology pipeline from the 2023 paper" |

If the answer isn't in the papers, it will say so clearly.

---

## ➕ Adding New Papers

1. Copy new PDFs into `papers/`
2. Run `python ingest.py` again
3. Restart the chatbot

---

## 📂 Multiple Research Projects

Duplicate the entire folder for each project:
```bash
cp -r research-chatbot research-chatbot-project2
cd research-chatbot-project2
# replace papers/, delete storage/ and page_images/, then run:
python ingest.py
chainlit run app.py --port 8001
```

---

## 🌐 Deploying Online

When ready to share with your group:

### Option A — Render.com (recommended)
1. Push the project to GitHub (include `storage/` and `page_images/`)
2. Create a Web Service on https://render.com pointing to your repo
3. Set `ANTHROPIC_API_KEY` in Render's environment variables
4. Set start command: `chainlit run app.py --host 0.0.0.0 --port $PORT`

### Option B — Hugging Face Spaces
1. Create a Space at https://huggingface.co (Docker runtime)
2. Upload all project files including `storage/` and `page_images/`
3. Add `ANTHROPIC_API_KEY` as a secret

---

## ⚙️ Tuning

| Setting | File | Default | Change if... |
|---|---|---|---|
| `TOP_K` | app.py | 4 | Answers feel incomplete → increase to 6 |
| `MAX_IMAGE_PAGES` | app.py | 2 | Want more visual context → increase (costs more) |
| `CHUNK_SIZE` | ingest.py | 512 | Answers too narrow → increase |
| `IMAGE_DPI` | ingest.py | 150 | Figures look blurry → increase to 200 |

---

## 🔧 Troubleshooting

| Problem | Solution |
|---|---|
| `pdftoppm not found` | Run `brew install poppler` |
| `ModuleNotFoundError` | Activate venv: `source venv/bin/activate` |
| `API key invalid` | Check key at console.anthropic.com |
| `Index not found` | Run `python ingest.py` first |
| Scanned PDFs — no text | Vision still works! The page image is sent to Claude even if text extraction is empty |
| Port already in use | `chainlit run app.py --port 8001` |

---

## 💡 Tips

- **Rename PDFs descriptively** — e.g. `smith-2023-neural-networks.pdf` — filenames appear in citations
- **Scanned PDFs work** — even if text extraction fails, Claude can read the page image directly
- **Vector/matplotlib figures are fully supported** — the page rasterization captures everything visible on the page regardless of whether it's raster or vector content in the PDF

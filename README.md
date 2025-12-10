# ⚡ FAST PDF Chat — Streamlit + Groq + FAISS

A high-speed PDF question-answering app using:
- Streamlit  
- Groq LLM (`llama-3.3-70b-versatile`)  
- FAISS vector search  
- Tesseract OCR fallback  
- LangChain text splitting  

### 🚀 Features
- Fast PDF processing (no CLIP, no slow vision models)
- Robust text extraction even when PDF pages are images
- Three answer modes:
  - Concise (short, PDF-only)
  - Detailed (PDF-heavy, page references)
  - Elaborate (PDF + external general knowledge)
- Page preview images for relevant chunks
- Super-safe `.content`-free LLM extraction

---

## 📦 Installation

```bash
git clone <your-repo-url>
cd fast-pdf-chat
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

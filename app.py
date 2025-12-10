import streamlit as st
import fitz
import os
import traceback
import pytesseract
from io import BytesIO
from PIL import Image
from typing import Optional, Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ========== BASIC CONFIG ==========
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80

pytesseract.pytesseract.tesseract_cmd = "/usr/bin/tesseract"

# Groq LLM
try:
    from groq import Groq
except:
    st.stop()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)

# 🔁 PUT YOUR WORKING GROQ MODEL HERE
GROQ_MODEL = "llama-3.3-70b-versatile"  # e.g. "llama-3.3-70b-versatile" or whatever is working now

embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

DEBUG_PATH = "/tmp/groq_resp_full_debug.txt"


# =============================================================
#  OCR (FAST)
# =============================================================
def ocr_image(img: Image.Image) -> str:
    try:
        return pytesseract.image_to_string(img).strip()
    except:
        return ""


# =============================================================
#  PDF → TEXT CHUNKS (FAST, NO CLIP)
# =============================================================
def process_pdf_fast(pdf_bytes: bytes):
    pdf = fitz.open(stream=pdf_bytes, filetype="pdf")

    all_text = []

    for page_index, page in enumerate(pdf, start=1):
        text = page.get_text("text").strip()

        if len(text) < 20:
            # fallback OCR for full page raster
            try:
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                img = Image.open(BytesIO(pix.tobytes("png"))).convert("RGB")
                text = ocr_image(img)
            except:
                pass

        all_text.append((page_index, text))

    pdf.close()
    chunks = make_chunks(all_text)
    return chunks


def make_chunks(text_data):
    docs = [
        Document(page_content=t, metadata={"page": p})
        for p, t in text_data
        if t and len(t.strip()) > 0
    ]
    if not docs:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    return splitter.split_documents(docs)


# =============================================================
#  VECTORSTORE
# =============================================================
def build_vectorstore(chunks):
    if not chunks:
        return None
    return FAISS.from_documents(chunks, embeddings)


def retrieve(vectorstore, query, k):
    """Retrieve top-k relevant chunks and format them with page numbers."""
    if not vectorstore:
        return [], "", []
    docs = vectorstore.similarity_search(query, k)
    combined = "\n\n".join(
        [f"[Page {d.metadata.get('page', '?')}]\n{d.page_content}" for d in docs]
    )
    pages = [d.metadata.get("page", "?") for d in docs]
    return docs, combined, pages


# =============================================================
#  SHOW RELEVANT PAGE IMAGES
# =============================================================
def show_page_images(pdf_bytes: bytes, pages):
    if not pdf_bytes or not pages:
        return

    try:
        pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception:
        return

    unique_pages = sorted({p for p in pages if isinstance(p, int)})
    if not unique_pages:
        pdf.close()
        return

    st.write("### Relevant pages (images from PDF)")
    for pno in unique_pages:
        page_index = pno - 1  # fitz is 0-based
        if 0 <= page_index < len(pdf):
            try:
                page = pdf[page_index]
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                img = Image.open(BytesIO(pix.tobytes("png"))).convert("RGB")
                st.image(img, caption=f"Page {pno}", use_column_width=True)
            except Exception:
                continue

    pdf.close()


# =============================================================
# SUPER ROBUST RESPONSE EXTRACTOR
# =============================================================
def extract_text(obj: Any, depth=0) -> Optional[str]:
    # SAFE RECURSIVE EXTRACTOR — never uses obj.content unless obj is NOT list
    if depth > 8 or obj is None:
        return None

    if isinstance(obj, str):
        return obj

    if isinstance(obj, (bytes, bytearray)):
        try:
            return obj.decode("utf-8", errors="ignore")
        except:
            return str(obj)

    if isinstance(obj, dict):
        # Try known keys
        for k in ("content", "text", "message", "output_text", "result"):
            if k in obj:
                r = extract_text(obj[k], depth + 1)
                if r:
                    return r
        # fallback: scan values
        for v in obj.values():
            r = extract_text(v, depth + 1)
            if r:
                return r
        return None

    if isinstance(obj, (list, tuple)):
        parts = []
        for item in obj:
            try:
                r = extract_text(item, depth + 1)
                if r:
                    parts.append(r)
            except:
                continue
        return "\n".join(parts) if parts else None

    # object-like
    for attr in ("content", "text", "message", "choices", "generations"):
        if hasattr(obj, attr):
            try:
                return extract_text(getattr(obj, attr), depth + 1)
            except:
                continue

    try:
        s = str(obj)
        return s if s and s != "None" else None
    except:
        return None


# =============================================================
# ULTRA SAFE LLM CALL (NO .content ERRORS EVER)
# =============================================================
def ask_groq(prompt: str) -> str:
    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as e:
        return f"LLM Error: {e}"

    try:
        text = extract_text(response)
        if text:
            return text.strip()
    except Exception as e:
        with open(DEBUG_PATH, "w") as f:
            f.write("Extraction error:\n")
            f.write("".join(traceback.format_exception(type(e), e, e.__traceback__)))
            f.write("\nResponse repr:\n")
            try:
                f.write(repr(response))
            except:
                f.write("<repr failed>")

        return f"LLM Error: extraction failed — see {DEBUG_PATH}"

    return "LLM Error: Could not read model response."


# =============================================================
# STREAMLIT UI
# =============================================================
st.set_page_config(page_title="FAST PDF Chat", layout="wide")
st.title("⚡ FAST PDF Chat (No CLIP, No Errors)")

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "history" not in st.session_state:
    st.session_state.history = []
if "pdf_bytes" not in st.session_state:
    st.session_state.pdf_bytes = None

st.header("Upload PDF")
uploaded = st.file_uploader("PDF", type="pdf")

if uploaded:
    with st.spinner("Processing PDF (fast)…"):
        pdf_bytes = uploaded.read()
        st.session_state.pdf_bytes = pdf_bytes

        chunks = process_pdf_fast(pdf_bytes)
        st.session_state.chunks = chunks
        st.session_state.vectorstore = build_vectorstore(chunks)

    st.success(f"PDF processed — chunks: {len(chunks)}")

st.header("Ask about the PDF")

query = st.text_input("Your question:")
k = st.number_input("Retriever K", 1, 10, 4)

# 🔀 Three answer modes
mode = st.radio(
    "Answer mode",
    [
        "Concise (short & direct)",
        "Detailed (PDF-heavy)",
        "Elaborate (with extra context)",
    ],
    index=0,
)

if st.button("Ask"):
    if not st.session_state.vectorstore:
        st.error("Upload a PDF first.")
    else:
        docs, combined, pages = retrieve(st.session_state.vectorstore, query, k)

        if mode.startswith("Concise"):
            # Short, direct, only from PDF
            style_instructions = (
                "Answer in 3–6 short bullet points. "
                "Be direct and avoid unnecessary explanation. "
                "Use ONLY the document excerpts. "
                "Do NOT use any knowledge outside the document."
            )

        elif mode.startswith("Detailed"):
            # Long answer, heavy on PDF content
            style_instructions = (
                "Give a detailed, thorough answer based primarily on the document excerpts. "
                "Quote, summarize, and connect multiple parts of the PDF. "
                "Mention many specific page numbers where relevant, like (Page 2), (Page 5). "
                "Do NOT invent or use outside knowledge; stay strictly within the document content. "
                "You may use headings and paragraphs for clarity."
            )

        else:  # Elaborate (with extra context)
            style_instructions = (
                "Give a detailed, well-structured explanation with headings and paragraphs. "
                "Use the document excerpts as the main factual source. "
                "You MAY use your general knowledge to clarify or expand on concepts, "
                "but the core factual answer MUST come from the document excerpts. "
                "If you add extra general context, put it under a separate heading:\n"
                "'Additional context (not directly from PDF)'."
            )

        prompt = f"""
You are a PDF question-answering assistant.

RULES:
1. Use the following document excerpts as your primary source of truth.
2. If the excerpts do NOT contain enough information to answer, say exactly:
   "I could not find the requested information in the document."
3. Ignore any excerpt that is clearly unrelated to the question.
4. When referring to the document, mention page numbers like: (Page 3).

ANSWER STYLE:
{style_instructions}

USER QUESTION:
{query}

DOCUMENT EXCERPTS:
{combined}

Now give the final answer below.

ANSWER:
"""

        answer = ask_groq(prompt)

        st.write("### Answer")
        st.write(answer)

        st.write("### Sources (pages)")
        st.write(sorted(set(pages)))

        # For Detailed (PDF-heavy), also show relevant images from those pages
        if mode.startswith("Detailed"):
            show_page_images(st.session_state.pdf_bytes, pages)

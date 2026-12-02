# RAG-Based Document Assistant

A Streamlit app for asking questions about text-based PDF documents. It extracts
page-aware text with PyPDF, splits it into overlapping chunks, embeds the chunks
with Sentence Transformers, retrieves relevant passages using FAISS, and asks
Google Gemini to answer from those passages. Answers include inline source
markers and expandable page references.

## Requirements

- Python 3.10 or newer
- A Google Gemini API key

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:GEMINI_API_KEY = "your-gemini-api-key"
streamlit run app.py
```

Alternatively, enter the key in the app's sidebar. The key is used for Gemini
requests and is not saved by the app. Gemini calls use stateless interactions;
document excerpts and prompts are not stored as server-side chat history.

The first run downloads the `sentence-transformers/all-MiniLM-L6-v2` embedding
model. Uploaded PDF text and its in-memory FAISS index are held in the current
Streamlit session; upload the document again after restarting the app. Scanned
PDFs without selectable text require OCR before they can be indexed.

## Project files

- `app.py` — Streamlit interface and session chat history
- `rag_assistant.py` — PDF extraction, chunking, vector search, and Gemini calls
- `requirements.txt` — Python dependencies

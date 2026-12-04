# RAG-Based Document Assistant

A Streamlit app for multilingual questions and document understanding over
text-based PDFs. It extracts page-aware text with PyPDF, splits it into
overlapping chunks, embeds the chunks with Sentence Transformers, retrieves
relevant passages using FAISS, and asks Google Gemini to answer from those
passages. Answers include inline source markers and expandable page references.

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

## Multilingual features

- Select English, Hindi, Punjabi, or Hinglish for responses, or choose Auto
  Detect. Hinglish responses use natural Roman-script Hindi-English. Detection
  recognizes Devanagari, Gurmukhi, and common romanized Hindi/Punjabi; mixed
  queries are passed to Gemini with instructions to preserve their language
  style. Queries are normalized to the detected document language for semantic
  retrieval only; the original question is retained for answer generation.
- English PDFs keep the existing English embedding model. Hindi and Punjabi
  PDFs use a multilingual MiniLM embedding model so their pages can be retrieved
  in-language; that model downloads on first use for those documents.
- Enable **Explain in simple language** to simplify grounded answers.
- Enable **Translate document** to translate all pages or selected PDF pages.
  Translations retain original page markers and flag uncertain wording for review.
- Generate short or detailed summaries, takeaways, dates, eligibility criteria,
  or action checklists in the selected language. Summary claims cite original
  PDF pages.
- Record a question in the sidebar and choose **Transcribe and ask**. Use
  **Listen to answer** to generate speech playback.

Non-English query preparation, translation, summaries, voice transcription, and
speech playback use Gemini model APIs and may incur additional API usage. Speech
playback uses the Gemini Interactions API with the `gemini-3.8-flash-tts` model.
Voice features are separate from the text-based chat flow. No new Python
package is required; Streamlit 1.50 or newer is required for the native audio
controls.

The first run downloads the `sentence-transformers/all-MiniLM-L6-v2` embedding
model. Uploaded PDF text and its in-memory FAISS index are held in the current
Streamlit session; upload the document again after restarting the app. Scanned
PDFs without selectable text require OCR before they can be indexed.

## Project files

- `app.py` — Streamlit interface, language settings, and session chat history
- `rag_assistant.py` — PDF extraction, chunking, vector search, multilingual
  Gemini requests, translation, summaries, and audio helpers
- `requirements.txt` — Python dependencies
